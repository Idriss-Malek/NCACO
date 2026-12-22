import argparse
import itertools
import random
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from ncaco.graph import Graph, complement

# DiffUCO MaxCut protocol (Sanokowski et al., 2024, Sec. 6 and App. B.2): BA graphs with m = 4, unit weights.
DATASETS = {
    'BA_small': (200, 300, {'train': 4000, 'val': 500, 'test': 500}),
    'BA_large': (800, 1200, {'train': 4000, 'val': 500, 'test': 500}),
}
# DiffUCO MIS protocol: RB graphs (Xu et al.'s model, their RBDatasetGenerator): n parts of k vertices each, a clique
# per part, and random edges between parts, with p ~ U(0.3, 1), n in [n_lo, n_hi) and k in [k_lo, k_hi) redrawn
# until the graph has between lo and hi vertices.
RB = {
    'RB_small': (200, 300, 20, 25, 5, 12, {'train': 4000, 'val': 500, 'test': 500}),
    'RB_large': (800, 1200, 40, 55, 20, 25, {'train': 4000, 'val': 500, 'test': 500}),
}
# Maximum clique (DiffUCO's and SDDS's MaxCl on RB-small): a maximum clique of G is a maximum independent set of its
# complement, so these datasets are the complements of RB_small's graphs, solved with --problem mis.
COMPL = {'RB_small_compl': 'RB_small'}
SEEDS = (123, 124, 125)  # DiffUCO's three runs; each run's seed is also its dataset seed
OFFSET = {'train': 0, 'val': 5, 'test': 4}  # DiffUCO seeds numpy with seed + offset for each split


def generate(lo, hi, count, seed):
    """DiffUCO's BADatasetGenerator draw for draw: the size, then one (unused) weight per edge, from numpy seeded with
    `seed`. So the sizes are theirs exactly. Their topology comes from Python's unseeded `random`; ours from Random(seed)."""
    rs, rng = np.random.RandomState(seed), random.Random(seed)
    out = []
    for _ in range(count):
        n = lo + rs.randint(hi - lo + 1)
        g = nx.barabasi_albert_graph(n, 4, seed=rng)
        rs.rand(g.number_of_edges())
        out.append((n, torch.tensor(list(g.edges))))
    return out


def generate_rb(lo, hi, n_lo, n_hi, k_lo, k_hi, count, seed):
    """DiffUCO's RBDatasetGenerator draw for draw: p, n, k and the pairs of parts from numpy seeded with `seed` (so
    the parameters and the sizes are theirs exactly, rejected draws included), the edges inside a pair from Python's
    `random`, which they never seeded; ours from Random(seed)."""
    rs, rng = np.random.RandomState(seed), random.Random(seed)
    out = []
    for _ in range(count):
        while True:
            p = rs.uniform(0.3, 1.0)
            n, k = rs.randint(n_lo, n_hi), rs.randint(k_lo, k_hi)
            a = np.log(k) / np.log(n)
            r = -a / np.log(1 - p)
            s = int(p * n ** (2 * a))
            parts = np.reshape(np.int64(range(n * k)), (n, k))
            edges = set()
            for _ in range(int(r * n * np.log(n) - 1)):
                i, j = rs.choice(n, 2, replace=False)
                new = set(itertools.product(parts[i, :], parts[j, :])) - edges
                edges |= set(rng.sample(tuple(new), k=min(s, len(new))))
            if lo <= n * k <= hi:
                break
        cliques = [c for part in parts for c in itertools.combinations(part, 2)]
        e = sorted({(min(int(u), int(v)), max(int(u), int(v))) for u, v in cliques + list(edges)})
        out.append((n * k, torch.tensor(e, dtype=torch.int16)))  # up to 57k edges per graph: 2 bytes per index on disk
    return out


def load(name, split, seed, limit=None):
    path = Path('data') / name / f'{split}_{seed}.pt'
    if not path.is_file():
        raise FileNotFoundError(f'Generate {path} with python -m ncaco.data --data {name} --split {split} --seed {seed}')
    rows = torch.load(path, weights_only=True)
    return [Graph(n, e.long()) for n, e in rows[:limit]]


def main():
    datasets = DATASETS | RB | {name: RB[base] for name, base in COMPL.items()}
    parser = argparse.ArgumentParser(description='Generate one dataset or all of them.')
    parser.add_argument('--data', choices=datasets)
    parser.add_argument('--split', choices=OFFSET)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--force', action='store_true', help='Regenerate existing files')
    args = parser.parse_args()
    for name in [args.data] if args.data else datasets:
        *params, splits = datasets[name]
        generator = generate if name in DATASETS else generate_rb
        for seed in SEEDS if args.seed is None else [args.seed]:
            for split, count in splits.items():
                if args.split and args.split != split:
                    continue
                path = Path('data') / name / f'{split}_{seed}.pt'
                if path.exists() and not args.force:
                    print('Skipping', path)
                    continue
                print('Generating', path, count, flush=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                rows = generator(*params, count, seed + OFFSET[split])
                if name in COMPL:
                    rows = [(n, complement(n, e.long()).short()) for n, e in rows]
                tmp = path.with_suffix('.tmp')
                torch.save(rows, tmp)
                tmp.replace(path)
                del rows


if __name__ == '__main__':
    main()
