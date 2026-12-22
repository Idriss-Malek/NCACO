import torch
import torch.nn.functional as F

NAME, SYMMETRIC = 'size', False
LAM = 1.2  # penalty per undominated vertex, as in DiffUCO; above 1, the 1-flip optima are the minimal dominating sets


def loss(bg, model, h, T=0.):
    """Relaxed energy per vertex: E|S| + LAM E(number of undominated vertices) under the product distribution
    with P(i in S) = sigmoid(margin_i / tau). The token o_+ means in the set.
    With a temperature T it is the mean-field free energy: minus T times the entropy of the readout."""
    z = model.margin(h) / model.tau
    out = F.logsigmoid(-z)  # log P(i not in S)
    f = torch.sigmoid(z) + LAM * torch.exp(out + torch.zeros_like(z).index_add(0, bg.dst, out[bg.src]))
    if T:
        f = f - T * model.entropy(h)
    return torch.zeros(bg.B, device=z.device).index_add(0, bg.batch, f) / bg.n_t


def undominated(s, src, dst):
    """1 where a vertex is neither in S = {s > 0} nor adjacent to it."""
    x = (s > 0).float()
    return (1 - x) * (torch.zeros_like(x).index_add(0, dst, x[src]) == 0)


def track(s, src, dst, w, edge_batch, batch, W, b, s_best):
    """Minus the size of the dominating set S + (its undominated vertices) of each rollout's decoded assignment,
    and the best value and assignment visited so far. Same arguments as maxcut.track."""
    c = -torch.zeros_like(b).index_add(0, batch, (s > 0).float() + undominated(s, src, dst))
    better = c > b
    return torch.where(better, c, b), torch.where(better[batch], s, s_best)


def value(bg, s):
    """Size of the dominating set S + (its undominated vertices), per graph."""
    return torch.zeros(bg.B, device=s.device).index_add(0, bg.batch, (s > 0).float() + undominated(s, bg.src, bg.dst))
