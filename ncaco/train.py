"""Train an NCA-CO model using the persistent pool."""
import argparse
import math
import random
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from tqdm import trange

from ncaco.config import config, parser, setup
from ncaco.data import load
from ncaco.graph import Batch
from ncaco.nca import NCA
from ncaco.solve import solve


def main():
    p = parser(__doc__)
    p.add_argument('--out', help='Checkpoint directory')
    p.add_argument('--resume', help='Resume optimizer and model from last.pt with a new pool')
    p.add_argument('--compile', action='store_true', help='Compile the cell update on CUDA')
    p.add_argument('--stop', type=int, help='Stop early without changing the cosine schedule')
    cli = p.parse_args()
    settings, problem = setup(cli.benchmark)
    dev = cli.device
    if cli.compile and dev != 'cuda':
        p.error('--compile requires CUDA')
    args = argparse.Namespace(**(config('training') | settings | vars(cli)))
    args.field = args.gated = True
    args.fused_val = dev == 'cuda' and settings.get('fused_val', False)
    args.checkpoint = settings.get('checkpoint', False)
    args.out = args.out or f'runs/{args.benchmark}/seed_{args.seed}'
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train = load(args.data, 'train', args.seed)
    val = load(args.data, 'val', args.seed, args.n_val)
    model = NCA().to(dev)
    if args.compile:
        torch._dynamo.config.specialize_float = True  # tau as a constant: symbolic, the field's 2 * tau is compiled for the CPU (needs a C++ compiler)
        model.update = torch.compile(model.update, dynamic=True)  # the number of firing cells changes every step
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=1e-5)
    print(f'{sum(q.numel() for q in model.parameters())} parameters, device {dev}')
    ema = {k: v.clone() for k, v in model.state_dict().items()} if args.ema else None

    start, best_val = 0, -float('inf')
    if args.resume:
        r = torch.load(args.resume, map_location=dev, weights_only=True)
        model.load_state_dict(r['raw'])
        ema = {k: v.clone() for k, v in r['model'].items()} if args.ema else None
        opt.load_state_dict(r['opt'])
        sched.load_state_dict(r['sched'])
        start, best_val = r['it'], r['best']
    pool = [(random.choice(train), None) for _ in range(args.pool)]
    last_eval = start
    stats = torch.zeros(4)  # sums since the last validation: loss of the fresh and of the pooled entries, settled cells, gradient norm
    for it in (bar := trange(start, args.stop or args.iters)):
        T = args.T0 * (max(0., 1 - it / args.anneal) if args.anneal else 1.)  # --anneal 0 holds T0
        idx = random.sample(range(args.pool), args.batch)
        graphs, states = [], []
        for k, i in enumerate(idx):
            g, h = (random.choice(train), None) if k < args.fresh else pool[i]
            if h is None:
                h = model.init(g.n, dev)
            else:
                h = h.to(dev)
                h = model.project(h + args.sigma * torch.randn_like(h))  # temperature
                if random.random() < args.p_dmg:  # destroy
                    cells = g.ball_cells(random.uniform(0.05, 0.1)).to(dev)
                    h[cells] = model.init(len(cells), dev)
                if random.random() < args.p_inst:  # reoptimize
                    g = g.rewire(random.uniform(0.05, 0.1))
            graphs.append(g)
            states.append(h)

        bg = Batch(graphs, dev)
        h = torch.cat(states)
        omega = model.attention(bg)
        for _ in range(args.N):
            fire = torch.rand(bg.n, device=dev) < args.p_fire
            if args.checkpoint:
                h = checkpoint(model.step, bg, h, omega, fire, use_reentrant=False)
            else:
                h = model.step(bg, h, omega, fire)
        end = problem.loss(bg, model, h, T)
        loss = end.mean()

        opt.zero_grad()
        loss.backward()
        with torch.no_grad():
            e = end
            stats += torch.stack([e[:args.fresh].mean(), e[args.fresh:].mean(), (model.mu(h).abs() > 0.99).float().mean(),
                                  torch.cat([q.grad.flatten() for q in model.parameters()]).norm()]).cpu()
        for q in model.parameters():
            q.grad /= q.grad.norm() + 1e-8
        opt.step()
        sched.step()
        if ema:
            for k, v in model.state_dict().items():
                ema[k].lerp_(v, 1 - args.ema)
        for i, g, state in zip(idx, graphs, h.detach().split(bg.sizes)):
            pool[i] = (g, state.cpu())

        if (it + 1) % args.eval_every == 0 or it + 1 == (args.stop or args.iters):
            if ema:  # validate and save the averaged weights
                raw = {k: v.clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema)
            torch.cuda.empty_cache()
            if args.fused_val:
                from ncaco.fused import weights
                weights.cache_clear()  # cached per model object, and its weights changed
            res = solve(model, val, dev, K=8, D=256, halvings=0, compile=args.compile, fused=args.fused_val, problem=problem)
            score = sum(c for c, _ in res) / len(val)  # higher is better: the cut, or minus the size
            torch.cuda.empty_cache()
            w = torch.cat([q.detach().flatten() for q in model.parameters()]).norm().item()
            fresh, pooled, settled, grad = (stats / (it + 1 - last_eval)).tolist()
            last_eval = it + 1
            stats.zero_()
            print(f'\nit {it + 1}  loss {loss.item():.4f}  val {problem.NAME} {abs(score):.2f}  weight norm {w:.1f}  '
                  f'fresh {fresh:.4f}  pooled {pooled:.4f}  settled {settled:.2f}  grad {grad:.3f}  T {T:.3f}', flush=True)
            ckpt = {'model': model.state_dict(), 'args': vars(args), 'it': it + 1, 'val': abs(score)}
            state = {'raw': raw if ema else model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'best': max(best_val, score)}
            torch.save({**ckpt, **state}, out / 'last.pt')  # what --resume needs
            if score > best_val:
                best_val = score
                torch.save(ckpt, out / 'best.pt')
            if ema:
                model.load_state_dict(raw)


if __name__ == '__main__':
    main()
