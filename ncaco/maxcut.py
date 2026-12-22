import torch

NAME, SYMMETRIC = 'cut', True  # s and -s are the same cut


def energy(bg, s):
    """Ising energy H = sum_ij w_ij s_i s_j per graph; with s = mu it is the relaxed energy."""
    return bg.edge_sum(bg.w * s[bg.src] * s[bg.dst])


def cut(bg, s):
    return (bg.W - energy(bg, s)) / 2


def loss(bg, model, h, T=0.):
    """Relaxed energy per unit of weight. With a temperature T it is the mean-field free energy: minus T times the
    entropy of the readout."""
    e = energy(bg, model.mu(h))
    if T:
        e = e - T * torch.zeros_like(e).index_add(0, bg.batch, model.entropy(h))
    return e / bg.Z


def track(s, src, dst, w, edge_batch, batch, W, b, s_best):
    """Cut of each rollout's decoded assignment (cut on plain tensors, so that torch.compile can fuse it) and the
    best cut and assignment visited so far."""
    c = (W - 0.5 * torch.zeros_like(W).index_add(0, edge_batch, w * s[src] * s[dst])) / 2
    better = c > b
    return torch.where(better, c, b), torch.where(better[batch], s, s_best)


value = cut
