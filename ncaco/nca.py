import torch
import torch.nn as nn
import torch.nn.functional as F


def aggregate(m, dst, n, how, deg):
    out = m.new_zeros(n, m.shape[1])
    if how == 'max':
        return out.scatter_reduce(0, dst[:, None].expand_as(m), m, 'amax', include_self=False)
    out = out.index_add(0, dst, m)
    return out / deg if how == 'mean' else out


class NCA(nn.Module):
    """NCA-CO. The state h holds the mutable slices [out; hid]; the input slice is bg.a."""

    def __init__(self, c_in=3, c_out=8, c_hid=64, group=8, aggs=('sum', 'sum', 'mean', 'max'),
                 d_y=32, edge_width=16, width=256, tau=0.1, field=True, gated=True):
        """field: the local field of the readouts is an input of the update. gated: the update is
        h + u * (c - h) with a learned gate u, and its input is layer-normalized."""
        super().__init__()
        self.c_mut, self.group, self.aggs, self.tau, self.field, self.gated = c_out + c_hid, group, aggs, tau, field, gated
        C = c_in + self.c_mut
        self.phi = nn.ModuleList(nn.Sequential(nn.Linear(2, edge_width), nn.ReLU(), nn.Linear(edge_width, 1)) for _ in aggs)
        self.U = nn.ModuleList(nn.Linear(C, d_y, bias=False) for _ in aggs)
        n_in = C + len(aggs) * d_y + 2 * field
        self.norm = nn.LayerNorm(n_in) if gated else nn.Identity()
        self.f = nn.Sequential(nn.Linear(n_in, width), nn.ReLU(),
                               nn.Linear(width, width), nn.ReLU(), nn.Linear(width, self.c_mut * (1 + gated)))
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def project(self, h):
        return F.normalize(h.reshape(-1, self.group), dim=-1).reshape_as(h)

    def init(self, n, device):
        return self.project(torch.randn(n, self.c_mut, device=device))

    def attention(self, bg):
        return torch.cat([phi(bg.e) for phi in self.phi], 1)

    def step(self, bg, h, omega, fire, noise=0.):
        """Only firing cells (boolean mask) perceive and update; the others keep their state."""
        idx, pos = fire.nonzero()[:, 0], fire.cumsum(0) - 1
        e = fire[bg.dst].nonzero()[:, 0]  # edges into firing cells (one host sync, not one per masked tensor)
        return h.index_copy(0, idx, self.update(bg.a, h, idx, bg.src[e], pos[bg.dst[e]], omega[e], bg.e[e, 0], bg.deg[idx], noise))

    def update(self, a, h, idx, src, dst, om, w, deg, noise):
        """New states of the firing cells idx, from the edges src -> dst into them (dst indexes idx; w: their normalized
        weights). This is the part that --compile wraps in torch.compile."""
        x = torch.cat([a, h], 1)
        z = [x[idx]] + [aggregate(om[:, l:l + 1] * U(x)[src], dst, len(idx), agg, deg)
                        for l, (U, agg) in enumerate(zip(self.U, self.aggs))]
        if self.field:  # mean over the neighbors of w_ij mu_j, and the cell's own mu times it (> 0: a flip lowers H)
            mu = self.mu(h)
            f = aggregate((w * mu[src])[:, None], dst, len(idx), 'mean', deg)
            z += [f, f * mu[idx, None]]
        dh = self.f(self.norm(torch.cat(z, 1)))
        if self.gated:  # (1 - u) h + u c
            dh = torch.sigmoid(dh[:, self.c_mut:]) * (dh[:, :self.c_mut] - h[idx])
        if noise:
            dh = dh + noise * torch.randn_like(dh)
        return self.project(h[idx] + dh)

    # Readout with tokens o_+ = e_0, o_- = e_1 of the output slice.
    def margin(self, h):
        return h[:, 0] - h[:, 1]

    def mu(self, h):
        return torch.tanh(self.margin(h) / (2 * self.tau))

    def confidence(self, h):
        return torch.sigmoid(self.margin(h).abs() / self.tau)

    def entropy(self, h):
        """Entropy of each cell's readout over its two tokens."""
        z = self.margin(h) / self.tau
        return F.softplus(z) - z * torch.sigmoid(z)

    def decode(self, h):
        return torch.where(self.margin(h) >= 0, 1., -1.)


def load(path, device):
    """A trained model and its checkpoint; the architecture flags come from the training arguments it stores."""
    c = torch.load(path, map_location=device, weights_only=True)
    a = c.get('args', {})
    model = NCA(field=a.get('field', False), gated=a.get('gated', False)).to(device)
    model.load_state_dict(c['model'])
    return model, c
