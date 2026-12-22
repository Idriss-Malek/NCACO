import torch

NAME, SYMMETRIC = 'mis', False
LAM = 1.2  # penalty per edge inside the set, as in DiffUCO's code; above 1, the 1-flip optima are the maximal independent sets


def loss(bg, model, h, T=0.):
    """Relaxed energy per vertex: -E|S| + LAM E(number of edges with both ends in S) under the product distribution
    with P(i in S) = sigmoid(margin_i / tau). The token o_+ means in the set.
    With a temperature T it is the mean-field free energy: minus T times the entropy of the readout."""
    p = torch.sigmoid(model.margin(h) / model.tau)
    f = -p + LAM / 2 * p * torch.zeros_like(p).index_add(0, bg.dst, p[bg.src])  # both directions of each edge: half
    if T:
        f = f - T * model.entropy(h)
    return torch.zeros(bg.B, device=p.device).index_add(0, bg.batch, f) / bg.n_t


def conflict(s, src, dst):
    """1 where a vertex of S = {s > 0} has a neighbor in S."""
    x = (s > 0).float()
    return x * (torch.zeros_like(x).index_add(0, dst, x[src]) > 0)


def track(s, src, dst, w, edge_batch, batch, W, b, s_best):
    """Size of S minus its vertices with a neighbor in S (an independent set) for each rollout's decoded assignment,
    and the best value and assignment visited so far. Same arguments as maxcut.track."""
    c = torch.zeros_like(b).index_add(0, batch, (s > 0).float() - conflict(s, src, dst))
    better = c > b
    return torch.where(better, c, b), torch.where(better[batch], s, s_best)


def value(bg, s):
    """Size of S minus its vertices with a neighbor in S, per graph."""
    return torch.zeros(bg.B, device=s.device).index_add(0, bg.batch, (s > 0).float() - conflict(s, bg.src, bg.dst))
