import math
import random

import torch

from ncaco import maxcut
from ncaco.graph import Batch, ranges


def halve(live, b, keys):
    """Niche-capped halving: niches are sign-canonical anchor keys; keep round-robin by in-niche rank."""
    groups, keep = {}, []
    for k, i in enumerate(live):
        groups.setdefault(i, []).append(k)
    for ks in groups.values():
        random.shuffle(ks)
        rank, count = {}, {}
        for k in sorted(ks, key=lambda k: -b[k]):
            key = tuple(keys[k])
            rank[k] = count.get(key, 0)
            count[key] = rank[k] + 1
        keep += sorted(ks, key=lambda k: (rank[k], -b[k]))[:math.ceil(len(ks) / 2)]
    return keep


@torch.no_grad()
def solve(model, graphs, device, K=64, D=1024, halvings=3, n_anchors=32, p_hi=0.5, p_lo=0.25, c_thr=0.95, sigma=0.05,
          compile=False, fused=False, problem=maxcut, destroy=0):
    """Return the highest visited score and its decoded state per graph.

    MDS uses negative set size. With destroy enabled, reset randomly selected
    cells and their neighbors periodically, leaving a full period to recover.
    """
    if fused:
        from ncaco.fused import solve as fused_solve  # needs Triton
        return fused_solve(model, graphs, device, K, D, halvings, n_anchors, p_hi, p_lo, c_thr, sigma, problem, destroy)
    live = [i for i in range(len(graphs)) for _ in range(K)]
    anchors = torch.stack([torch.randperm(g.n)[:n_anchors] for g in graphs]).to(device)
    checkpoints = {D * (j + 1) // (halvings + 1) for j in range(halvings)}
    best = [(-math.inf, None)] * len(graphs)
    step_track = torch.compile(problem.track, dynamic=True) if compile else problem.track

    base = Batch(graphs, device)
    bg = base.select(live)  # rollouts are copies of the base graphs, built on the device
    omega = model.attention(bg)
    h = model.init(bg.n, device)
    b = torch.full((bg.B,), -math.inf, device=device)
    s_best = torch.zeros(bg.n, device=device)
    for t in range(1, D + 1):
        fire = torch.rand(bg.n, device=device) < torch.where(model.confidence(h) > c_thr, p_lo, p_hi)
        h = model.step(bg, h, omega, fire, sigma)
        s = model.decode(h)
        b, s_best = step_track(s, bg.src, bg.dst, bg.w, bg.edge_batch, bg.batch, bg.W, b, s_best)

        if destroy and t % destroy == 0 and t <= D - destroy:
            hit = torch.rand(bg.n, device=device) < 0.008
            reset = hit.clone()
            reset[bg.dst[hit[bg.src]]] = True
            h[reset] = model.init(int(reset.sum()), device)

        if t in checkpoints or t == D:
            off = bg.off.tolist()
            for k, (i, bk) in enumerate(zip(live, b.tolist())):
                if bk > best[i][0]:
                    best[i] = (bk, s_best[off[k]:off[k] + bg.sizes[k]])
        if t in checkpoints:
            keys = s[bg.off[:, None] + anchors[torch.tensor(live, device=device)]]
            keep = halve(live, b.tolist(), (keys * keys[:, :1] if problem.SYMMETRIC else keys).tolist())
            k = torch.tensor(keep, device=device)
            nodes = ranges(bg.off[k], bg.n_t[k], sum(bg.sizes[j] for j in keep))
            h, s_best, b = h[nodes], s_best[nodes], b[k]
            live = [live[j] for j in keep]
            bg = base.select(live)
            omega = model.attention(bg)
    return best
