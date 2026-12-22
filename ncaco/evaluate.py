"""Evaluate a checkpoint on one seeded test set."""
from pathlib import Path

import torch
from tqdm import trange

from ncaco.config import config, parser, setup
from ncaco.data import load
from ncaco.nca import load as load_model
from ncaco.solve import solve


def main():
    p = parser(__doc__)
    p.add_argument('--budget', choices=['fast', 'medium', 'slow'], default='fast')
    p.add_argument('--checkpoint', type=Path, help='Use a custom checkpoint')
    p.add_argument('--batch', type=int, help='Graphs per batch')
    p.add_argument('--limit', type=int, help='Evaluate only the first N graphs')
    p.add_argument('--reference', action='store_true', help='Use PyTorch even on CUDA')
    args = p.parse_args()
    settings, problem = setup(args.benchmark)
    cfg = config('inference')
    if args.budget not in cfg[args.benchmark]:
        p.error(f'No {args.budget} budget for {args.benchmark}')
    params = cfg['shared'] | cfg[args.benchmark][args.budget]
    batch = args.batch if args.batch is not None else cfg['batch']
    if batch < 1 or (args.limit is not None and args.limit < 1):
        p.error('Batch and limit must be positive')
    fused = args.device == 'cuda' and not args.reference
    path = args.checkpoint or Path('models') / settings['models'] / f'seed_{args.seed}.pt'
    model, checkpoint = load_model(path, args.device)
    saved = checkpoint['args']
    if (saved['problem'], saved['data']) != (settings['problem'], settings['data']):
        p.error(f'{path} was trained for a different benchmark')
    model.eval()
    graphs = load(settings['data'], 'test', args.seed, args.limit)
    values = []
    for start in trange(0, len(graphs), batch):
        results = solve(model, graphs[start:start + batch], args.device,
                        fused=fused, problem=problem, **params)
        for score, _ in results:
            values.append(-score if settings['problem'] == 'mds' else score)
    print(f'NCA-CO {args.benchmark} {args.budget} seed={args.seed} '
          f'graphs={len(values)} mean={sum(values) / len(values):.6f}')


if __name__ == '__main__':
    main()
