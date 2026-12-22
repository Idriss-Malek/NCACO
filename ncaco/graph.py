import random

import networkx as nx
import torch


class Graph:
    """One graph with node and edge features."""

    def __init__(self, n, edges, w=None):
        self.n, self.edges = n, edges
        self.w = torch.ones(len(edges)) if w is None else w
        i, j = edges.T
        ones = torch.ones(len(edges))
        d = torch.zeros(n).index_add_(0, i, ones).index_add_(0, j, ones)
        s_abs = torch.zeros(n).index_add_(0, i, self.w.abs()).index_add_(0, j, self.w.abs())
        s_sgn = torch.zeros(n).index_add_(0, i, self.w).index_add_(0, j, self.w)
        self.a = torch.stack([d / d.mean(), s_abs / s_abs.mean(), s_sgn / s_abs], 1)
        self.e = torch.stack([self.w / self.w.abs().mean(), d.mean() / (d[i] * d[j]).sqrt()], 1)

    def nx(self):
        g = nx.empty_graph(self.n)
        g.add_edges_from(self.edges.tolist())
        return g

    def ball_cells(self, frac):
        """Cells of random balls of radius 1-2 covering `frac` of the graph (destroy), nearest shells first as in a BFS."""
        target, hit = max(1, int(frac * self.n)), {}
        while len(hit) < target:
            shell = torch.tensor([random.randrange(self.n)])
            cells, ball = [shell], torch.zeros(self.n, dtype=torch.bool)
            ball[shell] = True
            for _ in range(random.randint(1, 2)):
                inner = torch.zeros(self.n, dtype=torch.bool)
                inner[shell] = True
                m = inner[self.edges]
                nb = torch.cat([self.edges[:, 1][m[:, 0]], self.edges[:, 0][m[:, 1]]]).unique()
                shell = nb[~ball[nb]]
                ball[shell] = True
                cells.append(shell)
            for v in torch.cat(cells).tolist():
                if len(hit) < target:
                    hit[v] = None
        return torch.tensor(list(hit))

    def rewire(self, frac):
        """Degree-preserving double-edge swaps on `frac` of the edges (reoptimize), as nx.double_edge_swap: random edges
        (u, v) and (x, y) become (u, x) and (v, y) unless that makes a self-loop or a parallel edge. Done in rounds of
                swaps on disjoint pairs of edges. Training graphs have unit weights."""
        pairs = self.n * (self.n - 1) // 2
        if 2 * len(self.edges) > pairs:  # dense (a complement graph): almost every swap would make an existing edge
            k = len(self.edges)
            c = Graph(self.n, complement(self.n, self.edges)).rewire(frac * k / max(1, pairs - k))  # same number of swaps
            return Graph(self.n, complement(self.n, c.edges))
        e, n = self.edges.clone(), self.n
        k, done = max(1, int(frac * len(e) / 2)), 0
        key = lambda s, t: torch.minimum(s, t) * n + torch.maximum(s, t)
        for _ in range(100):
            if done >= k:
                break
            p = torch.randperm(len(e))[:2 * min(k - done, len(e) // 2)].view(-1, 2)
            a, b = (torch.where(torch.rand(len(p), 1) < 0.5, f, f.flip(1)) for f in (e[p[:, 0]], e[p[:, 1]]))  # random directions
            k1, k2 = key(a[:, 0], b[:, 0]), key(a[:, 1], b[:, 1])  # (u, x) and (v, y)
            old = key(e[:, 0], e[:, 1]).sort().values
            has = lambda q: old[torch.searchsorted(old, q).clamp(max=len(old) - 1)] == q
            ok = (a[:, 0] != b[:, 0]) & (a[:, 1] != b[:, 1]) & ~has(k1) & ~has(k2) & (k1 != k2)
            _, inv, cnt = torch.unique(torch.cat([k1, k2]).masked_fill(~ok.repeat(2), -1), return_inverse=True, return_counts=True)
            ok &= (cnt[inv[:len(p)]] == 1) & (cnt[inv[len(p):]] == 1)  # no two swaps make the same edge
            i = ok.nonzero().flatten()[:k - done]
            e[p[i, 0]] = torch.stack([a[i, 0], b[i, 0]], 1)
            e[p[i, 1]] = torch.stack([a[i, 1], b[i, 1]], 1)
            done += len(i)
        return Graph(self.n, e)


def complement(n, e):
    """Edges (i < j) of the complement of the graph with n vertices and edges e."""
    i, j = torch.triu_indices(n, n, 1)
    keep = ~torch.isin(i * n + j, e.min(1).values.long() * n + e.max(1).values.long())
    return torch.stack([i[keep], j[keep]], 1)


def ranges(start, count, total):
    """Concatenation of arange(s, s + c) over the pairs of start and count (total = sum of count)."""
    off = count.cumsum(0) - count
    return (torch.arange(total, device=count.device) + (start - off).repeat_interleave(count, output_size=total))


class Batch:
    """Disjoint union of graphs, with both edge directions."""

    def __init__(self, graphs, device):
        self.sizes, self.ms = [g.n for g in graphs], [len(g.edges) for g in graphs]
        self.n, self.B = sum(self.sizes), len(graphs)
        self.n_t, self.m_t = torch.tensor([self.sizes, self.ms], device=device)
        self.off, self.eoff = self.n_t.cumsum(0) - self.n_t, self.m_t.cumsum(0) - self.m_t
        eb = torch.arange(self.B, device=device).repeat_interleave(self.m_t)  # the graph of each undirected edge
        # each per-graph tensor goes to the device once (a copy of a few MB costs more than the rest of this)
        edges = torch.cat([g.edges for g in graphs]).to(device) + self.off[eb][:, None]
        w, e = torch.cat([g.w for g in graphs]).to(device), torch.cat([g.e for g in graphs]).to(device)
        self.src, self.dst = torch.cat([edges[:, 0], edges[:, 1]]), torch.cat([edges[:, 1], edges[:, 0]])
        self.w, self.e = torch.cat([w, w]), torch.cat([e, e])
        self.a = torch.cat([g.a for g in graphs]).to(device)
        self.batch = torch.arange(self.B, device=device).repeat_interleave(self.n_t)
        self.edge_batch = self.batch[self.src]
        self.deg = torch.bincount(self.dst, minlength=self.n).clamp(min=1).float()[:, None]
        self.W = torch.zeros(self.B, device=device).index_add_(0, eb, w)
        self.Z = torch.zeros(self.B, device=device).index_add_(0, eb, w.abs())

    def select(self, idx):
        """Batch of copies of graphs idx (a list, repeats allowed) of this one, built on the device; the same as
        Batch([graphs[i] for i in idx]) without going through the graphs again."""
        b, i, M = Batch.__new__(Batch), torch.tensor(idx, device=self.a.device), len(self.src) // 2
        b.sizes, b.ms = [self.sizes[k] for k in idx], [self.ms[k] for k in idx]
        b.n, b.B, m = sum(b.sizes), len(idx), sum(b.ms)
        b.n_t, b.m_t = self.n_t[i], self.m_t[i]
        b.off, b.eoff = b.n_t.cumsum(0) - b.n_t, b.m_t.cumsum(0) - b.m_t
        nodes, fe = ranges(self.off[i], b.n_t, b.n), ranges(self.eoff[i], b.m_t, m)  # forward edges: first half
        shift = (b.off - self.off[i]).repeat_interleave(b.m_t, output_size=m)
        u, v = self.src[fe] + shift, self.dst[fe] + shift
        b.src, b.dst = torch.cat([u, v]), torch.cat([v, u])
        b.w, b.e = self.w[fe].repeat(2), self.e[fe].repeat(2, 1)
        b.a, b.deg = self.a[nodes], self.deg[nodes]
        b.batch = torch.arange(b.B, device=i.device).repeat_interleave(b.n_t, output_size=b.n)
        b.edge_batch = b.batch[b.src]
        b.W, b.Z = self.W[i], self.Z[i]
        return b

    def edge_sum(self, x):
        """Per-graph sum over undirected edges of a quantity given on directed edges."""
        return 0.5 * torch.zeros(self.B, device=x.device).index_add(0, self.edge_batch, x)
