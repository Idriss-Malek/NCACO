"""Test graphs of other types, for the generalization of the models trained on BA-small (MaxCut, MDS) and RB-small (MIS):
100 graphs per family, n uniform in [200, 300] (as BA-small and RB-small) unless stated, numpy/networkx seeded with 0;
isolated vertices (ER8, RGG) are dropped.
Writes data/OOD_<family>/test_0.pt in the format of ncaco/data.py (a list of (n, edges)).
  ER8      Erdos-Renyi, mean degree 8 (that of BA-small: 2m = 8)
  HK       Holme-Kim (networkx powerlaw_cluster_graph, m = 4, triangle probability 0.5): BA with clustering
  WS       Watts-Strogatz, k = 8, rewiring 0.1
  RR3, RR8 random regular, degree 3 and 8 (n even)
  RGG      random geometric graph in the unit square, radius for mean degree 8
  ER15     Erdos-Renyi p = 0.15 (about the density of RB-small, mean degree ~37)
  ER15L    Erdos-Renyi p = 0.15, n in [700, 800], 32 graphs (DIMES's ER-[700-800])
  Gset     14 unit-weight MaxCut instances from Stanford (downloaded once)
Usage: python -m ncaco.ood_data [--data Gset]"""
import argparse
import math
from pathlib import Path
from urllib.request import urlopen

import networkx as nx
import numpy as np
import torch


def edges(g):
    g = nx.convert_node_labels_to_integers(nx.subgraph(g, [v for v in g if g.degree(v) > 0]))  # isolated vertices dropped
    e = torch.tensor(sorted((min(a, b), max(a, b)) for a, b in g.edges() if a != b), dtype=torch.long).reshape(-1, 2)
    return g.number_of_nodes(), e


FAM = {
    'ER8': lambda n, r: nx.gnp_random_graph(n, 8 / (n - 1), seed=r),
    'HK': lambda n, r: nx.powerlaw_cluster_graph(n, 4, 0.5, seed=r),
    'WS': lambda n, r: nx.watts_strogatz_graph(n, 8, 0.1, seed=r),
    'RR3': lambda n, r: nx.random_regular_graph(3, n + n % 2, seed=r),
    'RR8': lambda n, r: nx.random_regular_graph(8, n, seed=r),
    'RGG': lambda n, r: nx.random_geometric_graph(n, math.sqrt(8 / (math.pi * (n - 1))), seed=r),
    'ER15': lambda n, r: nx.gnp_random_graph(n, 0.15, seed=r),
    'ER15L': lambda n, r: nx.gnp_random_graph(n, 0.15, seed=r),
}

GSET_URL = 'https://web.stanford.edu/~yyye/yyye/Gset/'
# Best-known cuts used in the paper, in test-set order (arXiv:1803.06496).
GSET = {
    'G1': 11624, 'G2': 11620, 'G3': 11622, 'G4': 11646, 'G5': 11631,
    'G14': 3064, 'G15': 3050, 'G16': 3052, 'G17': 3047,
    'G43': 6660, 'G44': 6650, 'G45': 6654, 'G46': 6649, 'G47': 6657,
}


def read_gset(name, raw):
    """Validate a unit-weight Gset instance and convert it to zero-based edges."""
    path = raw / name
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(GSET_URL + name, timeout=60) as response:
            content = response.read()

    header, *lines = content.splitlines()
    n, m = map(int, header.split()[:2])
    pairs = []
    for line in lines:
        if not line.strip():
            continue
        a, b, w = map(int, line.split())
        if w != 1 or a == b or not (1 <= a <= n and 1 <= b <= n):
            raise ValueError(f'{name}: invalid unit-weight edge {line!r}')
        pairs.append((min(a, b) - 1, max(a, b) - 1))
    if len(pairs) != m or len(set(pairs)) != m:
        raise ValueError(f'{name}: expected {m} distinct edges')
    if not path.exists():
        path.write_bytes(content)
    return n, torch.tensor(sorted(pairs), dtype=torch.long)


def generate_gset(out):
    raw = Path('data/gset_raw')
    raw.mkdir(parents=True, exist_ok=True)
    graphs = [read_gset(name, raw) for name in GSET]
    (out / 'names.txt').write_text('\n'.join(GSET), encoding='utf-8')
    header = '# best-known cuts, from the best-known column of the Gset table of arXiv 1803.06496 (checked 2026-10-14); order of names.txt\n'
    cuts = ''.join(f'{name} {score}\n' for name, score in GSET.items())
    (out / 'bks.txt').write_text(header + cuts, encoding='utf-8')
    return graphs


def generate_synthetic(name):
    # Reset for each family so a standalone run reproduces the full run.
    rng = np.random.default_rng(0)
    count, lo, hi = (32, 700, 801) if name == 'ER15L' else (100, 200, 301)
    return [edges(FAM[name](int(rng.integers(lo, hi)), int(rng.integers(2 ** 31))))
            for _ in range(count)]


def main():
    families = [*FAM, 'Gset']
    parser = argparse.ArgumentParser(description='Generate the out-of-distribution test sets.')
    parser.add_argument('--data', choices=families, help='Generate one family (default: all)')
    args = parser.parse_args()
    for name in [args.data] if args.data else families:
        out = Path('data') / f'OOD_{name}'
        out.mkdir(parents=True, exist_ok=True)
        graphs = generate_gset(out) if name == 'Gset' else generate_synthetic(name)
        torch.save(graphs, out / 'test_0.pt')
        print(f'{name}: {len(graphs)} graphs saved to {out}/test_0.pt', flush=True)


if __name__ == '__main__':
    main()
