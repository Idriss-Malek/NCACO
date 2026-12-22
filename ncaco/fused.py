"""Fused inference on CUDA (Triton, no backward): solve(fused=True). For the default model (heads sum, sum, mean, max;
72 state channels in groups of 8; MLP of width 256).

The algorithm of ncaco.solve.solve, organized for speed. The results are equal statistically, not bit for bit. A step
is four kernels (five for the gated model), and a host sync every 8 steps only:
- Every kernel is bound to its arguments once per solve (Launch) and launched through its compiled handle, and the MLP
  input is allocated once.
- The host reads the number of firing cells every 8 steps (and after a halving): waiting for it leaves the device
  idle. In between, the kernels are launched for a bound on it, cap (the last count read plus 1/32): the
  update kernels read the count on the device, and the perception programs past it work on stale cells, for nothing.
  If a count ever exceeds its bound, cells were left out, and the solve is run again reading every count.
- The state is one buffer X = [h | a | 0] with 80 columns (a row is five cache lines), updated in place at the firing
  cells, with the readout margin h_0 - h_1 of every cell in a vector m. The value projections ux of every cell are
  kept from step to step in FP16, interleaved (column d * 4 + head), and only the firing cells' rows are recomputed.
- The attention and the edges sorted by destination (CSR) are computed once per batch, on the base graphs. The
  kernels read them (int32, shared by all the rollouts of a graph, so they stay in the cache) through the base cell
  of each cell. No per-rollout copy of the edges is built.
- _fire: the firing mask from a counter-based random generator, compacted into the list of firing cells through an
  atomic counter (the list is in no particular order; every cell's update depends only on its own index).
- _perceive: one program per firing cell walks its incoming edges, 8 at a time, each thread reading the four heads
  of its d in one load, and writes the MLP input z = [x_i | y_i] (208 columns, FP16).
- _block: one program per 64 firing cells runs the update MLP with tensor cores (tl.dot; the second layer 32 columns
  at a time, each consumed by the third at once, so no activation goes through memory), then noise, residual,
  projection onto the unit-norm groups, the write into X and m, and the new value projections into ux.
- _cut_best: one program per live rollout computes the cut and updates the best cut and assignment (for the
  dominating set and the independent set, _size_best: the same program marks the vertices with a neighbor in the
  set, then counts).
- Optionally (destroy_every), every so many steps the cells of radius-1 balls around random seeds get a fresh state,
  as pooled states do in training: the rollouts then keep improving instead of settling in a 1-flip optimum.
- The architecture flags of NCA: with field, the perception kernel also computes the local field of the readouts and
  writes it into two of the zero columns of z. With gated, the perception kernel writes z layer-normalized (the norm's
  scale and shift are in the first layer's weights), _hidden runs the two hidden layers and writes the second one to
  memory (the gate's extra accumulators would not fit in the registers of _block), and _tail does the last layer,
  with the candidate and the gate as one product with interleaved columns, then the gated update.
- A halving copies nothing: the dropped rollouts stay where they are and their cells never fire again (margin inf).
  The rollouts keep their slot, and `live` lists the slots of the live ones, graph by graph (every graph always has
  the same number of them). The halving runs on the device, one program per graph (_halve), as does the best value
  of each graph (_collect), so a checkpoint has no host sync. The best assignment of a graph is not copied before the
  end: it stays in s_best, which a dropped rollout never writes again.
- The initial states, with their margins and value projections, come from one kernel (_init). The model's matrices
  are prepared once per model (weights), and the solutions come back as slices of one tensor.
"""
import functools
import math
import random
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from ncaco import maxcut
from ncaco.graph import Batch, ranges

CX = 80  # columns of X


class Launch:
    """A kernel bound to its arguments: Launch(kernel, *args, **consts), then launch(grid, name=value, ...) with the
    arguments that changed. After the first launch it goes through the compiled kernel's handle: Triton's own path
    recomputes the specialization of every argument at each launch."""

    def __init__(self, kernel, *args, **consts):
        self.kernel, self.args, self.consts, self.k = kernel, list(args), consts, None
        self.pos = {name: i for i, name in enumerate(kernel.arg_names)}
        self.tail = [consts[name] for name in kernel.arg_names[len(args):]]  # the constants, in the kernel's order

    def __call__(self, grid, **changed):
        for name, value in changed.items():
            self.args[self.pos[name]] = value
        if self.k is None:  # compiles if needed, launches, and returns the compiled kernel (nothing in the CPU interpreter)
            self.k = self.kernel[(grid,)](*self.args, **self.consts)
        else:
            self.k[(grid, 1, 1)](*self.args, *self.tail)


@triton.jit
def _hash(x):
    """A 32-bit mixer (lowbias32) of the uint32 block x."""
    x = x ^ (x >> 16)
    x = (x * 0x7feb352d).to(tl.uint32)
    x = x ^ (x >> 15)
    x = (x * 0x846ca68b).to(tl.uint32)
    return x ^ (x >> 16)


@triton.jit(do_not_specialize=['t', 'n', 'key'])  # or one more compilation whenever one of them is 1 or a multiple of 16
def _fire(m, idx, count, t, n, key, inv_tau, logit, p_lo, p_hi, BLOCK: tl.constexpr):
    """The cells that fire at step t, into idx in no particular order, and their number into count[t] (zero before): a
    cell fires with probability p_lo if sigmoid(|m| / tau) > c_thr (logit is the same threshold on |m| / tau), p_hi
    otherwise."""
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.abs(tl.load(m + o, mask=o < n, other=float('inf')))
    u = (_hash((o ^ key).to(tl.uint32)) >> 8).to(tl.float32) * (1.0 / 16777216.0)
    fire = (u < tl.where(a * inv_tau > logit, p_lo, p_hi)) & (a < 1e30)  # the cells of a dropped rollout have m = inf
    f = fire.to(tl.int32)
    pos = tl.atomic_add(count + t, tl.sum(f)) + tl.cumsum(f) - 1  # this block's range of idx
    tl.store(idx + pos, o.to(tl.int64), mask=fire)


@triton.jit
def _perceive(X, ux, om, src, rowptr, bc, cells, z, m, wc, inv_tau, CX: tl.constexpr, CXP: tl.constexpr, D: tl.constexpr,
              E: tl.constexpr, FC: tl.constexpr, FIELD: tl.constexpr, NORM: tl.constexpr, NR: tl.constexpr):
    """z = [x_i | y_i] in FP16 for the firing cells `cells`, one program per cell (row = rank in cells): y_i are the heads
    (sum, sum, mean, max) of NCA.update, interleaved, from the value projections ux and the destination-sorted edges of
    the base graphs (src, om, rowptr, and their normalized weights wc for the field); bc is the base cell of each cell."""
    pid = tl.program_id(0)
    c = tl.load(cells + pid)
    b = tl.load(bc + c)
    start = tl.load(rowptr + b)
    end = tl.load(rowptr + b + 1)
    shift = c - b
    col = tl.arange(0, D)[:, None] * 4 + tl.arange(0, 4)[None, :]  # [D, 4]: the column of (d, head)
    head = col % 4
    s = tl.zeros([D, 4], dtype=tl.float32)
    mx = tl.full([D, 4], float('-inf'), dtype=tl.float32)
    for e0 in range(start, end, E):  # E incoming edges at a time
        e = e0 + tl.arange(0, E)
        live = e < end
        j = tl.load(src + e, mask=live, other=0) + shift
        v = tl.load(ux + j[:, None, None] * (4 * D) + col[None, :, :], mask=live[:, None, None], other=0.0).to(tl.float32)
        w = tl.load(om + e[:, None, None] * 4 + head[None, :, :], mask=live[:, None, None], other=0.0)
        p = w * v
        s += tl.sum(p, axis=0)
        mx = tl.maximum(mx, tl.max(tl.where(live[:, None, None], p, float('-inf')), axis=0))
    cnt = end - start
    # heads: sum, sum, mean, max (scatter_reduce amax with include_self=False leaves 0 where nothing arrives)
    y = tl.where(head == 3, tl.where(cnt > 0, mx, 0.0), tl.where(head == 2, s / tl.maximum(cnt, 1).to(tl.float32), s))
    o = tl.arange(0, CXP)
    row = tl.load(X + c * CX + o, mask=o < CX, other=0.0)  # the cell's own state
    if FIELD:  # the field and the cell's own mu times it, in the zero columns FC and FC + 1
        fs = tl.zeros([32], dtype=tl.float32)
        for f0 in range(start, end, 32):  # w_ij mu_j, mu = tanh(m / 2 tau). Its own loop, one edge per thread: in the
            ef = f0 + tl.arange(0, 32)  # loop above, every thread would compute it for all of its E edges
            lf = ef < end
            jf = tl.load(src + ef, mask=lf, other=0) + shift
            mu = 2.0 * tl.sigmoid(tl.load(m + jf, mask=lf, other=0.0) * inv_tau) - 1.0
            fs += tl.where(lf, tl.load(wc + ef, mask=lf, other=0.0) * mu, 0.0)
        f = tl.sum(fs) / tl.maximum(cnt, 1).to(tl.float32)
        row = tl.where(o == FC, f, tl.where(o == FC + 1, f * (2.0 * tl.sigmoid(tl.load(m + c) * inv_tau) - 1.0), row))
    if NORM:  # layer norm over the NR features (the padding columns are zero; their weights too)
        mean = (tl.sum(row) + tl.sum(y)) / NR
        rstd = 1.0 / tl.sqrt((tl.sum(row * row) + tl.sum(y * y)) / NR - mean * mean + 1e-5)
        row = (row - mean) * rstd
        y = (y - mean) * rstd
    zrow = z + pid.to(tl.int64) * (CX + 4 * D)
    tl.store(zrow + CX + col, y.to(tl.float16))
    tl.store(zrow + o, row.to(tl.float16), mask=o < CX)


@triton.jit
def _normal(c, key, sigma, J0: tl.constexpr, G: tl.constexpr, S: tl.constexpr, H: tl.constexpr):
    """sigma times standard normals for the columns J0 .. J0 + G * S of the cells c, as [M, G, S]: Box-Muller with both
    outputs, one pair of uniforms for two columns."""
    jp = J0 + tl.arange(0, G)[:, None] * S + 2 * tl.arange(0, S // 2)[None, :]
    h = _hash(((c[:, None, None] * H + jp[None, :, :]) ^ key).to(tl.uint32))
    u1 = ((h >> 8).to(tl.float32) + 1.0) * (1.0 / 16777216.0)
    u2 = (_hash(h + 0x9e3779b9) >> 8).to(tl.float32) * (6.283185307179586 / 16777216.0)
    r = sigma * tl.sqrt(-2.0 * tl.log(u1))
    return tl.interleave(r * tl.cos(u2), r * tl.sin(u2))


@triton.jit
def _renew(X, d, g, c, live, key, sigma, J0: tl.constexpr, G: tl.constexpr, S: tl.constexpr, H: tl.constexpr, CX: tl.constexpr,
           GATED: tl.constexpr):
    """Columns J0 .. J0 + G * S of the rows c of X, as [M, G, S]: the state columns (below H) become
    project(x + d + sigma * noise) and are written back; the others are returned as they are. With GATED, d is the
    candidate and g the gate logits: the update is x + sigmoid(g) (d - x)."""
    j = J0 + tl.arange(0, G)[:, None] * S + tl.arange(0, S)[None, :]
    mut = (j < H)[None, :, :]
    x = tl.load(X + c[:, None, None] * CX + j[None, :, :], mask=live[:, None, None], other=0.0)
    if GATED:
        d = tl.sigmoid(g) * (d - x)
    v = x + d + _normal(c, key, sigma, J0, G, S, H)
    v = v / tl.maximum(tl.sqrt(tl.sum(v * v, axis=2)), 1e-12)[:, :, None]
    v = tl.where(mut, v, x)
    tl.store(X + c[:, None, None] * CX + j[None, :, :], v, mask=live[:, None, None] & mut)
    return v


@triton.jit
def _layer1(z, W1, b1, r, live, M: tl.constexpr, ZW: tl.constexpr, HW: tl.constexpr, KZ: tl.constexpr):
    """The first hidden layer for the rows r of z, KZ columns at a time (ZW need not be a multiple of KZ), in FP16."""
    nk, nh = tl.arange(0, KZ), tl.arange(0, HW)
    acc = tl.zeros([M, HW], dtype=tl.float32)
    for k in range(0, ZW, KZ):
        a = tl.load(z + r[:, None] * ZW + (k + nk)[None, :], mask=live[:, None] & (k + nk < ZW)[None, :], other=0.0)
        acc = tl.dot(a, tl.load(W1 + (k + nk)[:, None] * HW + nh[None, :], mask=(k + nk < ZW)[:, None], other=0.0), acc)
    return tl.maximum(acc + tl.load(b1 + nh)[None, :], 0.0).to(tl.float16)


@triton.jit(do_not_specialize=['t', 'cap'])
def _hidden(z, W1, b1, W2, b2, h2, count, t, cap, M: tl.constexpr, ZW: tl.constexpr, HW: tl.constexpr, PW: tl.constexpr):
    """The two hidden layers of the update MLP for M rows of z (of its first n = min(count[t], cap)), into h2 (FP16): the
    first one stays in registers, the second is computed PW columns at a time."""
    n = tl.minimum(tl.load(count + t), cap)
    if tl.program_id(0) * M < n:
        r = (tl.program_id(0) * M + tl.arange(0, M)).to(tl.int64)
        live = r < n
        h1 = _layer1(z, W1, b1, r, live, M, ZW, HW, 32)
        npw, nh = tl.arange(0, PW), tl.arange(0, HW)
        for p in range(0, HW, PW):
            h = tl.dot(h1, tl.load(W2 + nh[:, None] * HW + (p + npw)[None, :]))
            tl.store(h2 + r[:, None] * HW + (p + npw)[None, :], tl.maximum(h + tl.load(b2 + p + npw)[None, :], 0.0).to(tl.float16), mask=live[:, None])


@triton.jit(do_not_specialize=['t', 'cap', 'key'])
def _block(z, W1, b1, W2, b2, W3, b3, Wp, X, m, ux, cells, count, t, cap, key, sigma, M: tl.constexpr, S: tl.constexpr,
           H: tl.constexpr, CX: tl.constexpr, NY: tl.constexpr, ZW: tl.constexpr, HW: tl.constexpr, PW: tl.constexpr):
    """In place, at the firing cells of step t (the first n = min(count[t], cap) of `cells`) with MLP input z, M per
    program: X and m become their new states and margins (h + f(z) plus sigma * noise, projected onto the unit-norm
    groups), and ux their value projections."""
    n = tl.minimum(tl.load(count + t), cap)
    if tl.program_id(0) * M < n:
        r = (tl.program_id(0) * M + tl.arange(0, M)).to(tl.int64)  # rows of z
        live = r < n
        c = tl.load(cells + r, mask=live, other=0)
        n16, n64, npw, nh = tl.arange(0, 16), tl.arange(0, 64), tl.arange(0, PW), tl.arange(0, HW)
        h1 = _layer1(z, W1, b1, r, live, M, ZW, HW, 16)
        lo = tl.zeros([M, 64], dtype=tl.float32)  # dh, columns 0 to 63
        hi = tl.zeros([M, 16], dtype=tl.float32)  # and 64 to 79 (zero past H)
        for p in range(0, HW, PW):  # second layer PW columns at a time, each consumed by the third at once
            h2 = tl.dot(h1, tl.load(W2 + nh[:, None] * HW + (p + npw)[None, :]))
            h2 = tl.maximum(h2 + tl.load(b2 + p + npw)[None, :], 0.0).to(tl.float16)
            lo = tl.dot(h2, tl.load(W3 + (p + npw)[:, None] * CX + n64[None, :]), lo)
            hi = tl.dot(h2, tl.load(W3 + (p + npw)[:, None] * CX + 64 + n16[None, :]), hi)
        lo += tl.load(b3 + n64)[None, :]
        hi += tl.load(b3 + 64 + n16)[None, :]
        lo = _renew(X, tl.reshape(lo, [M, 8, S]), lo, c, live, key, sigma, 0, 8, S, H, CX, False)  # the new rows, same columns
        hi = _renew(X, tl.reshape(hi, [M, 2, S]), hi, c, live, key, sigma, 64, 2, S, H, CX, False)
        _finish(lo, hi, c, live, m, ux, Wp, M, S, NY)


@triton.jit(do_not_specialize=['t', 'cap', 'key'])
def _tail(h2, W, b, Wh, bh, Wp, X, m, ux, cells, count, t, cap, key, sigma, M: tl.constexpr, S: tl.constexpr, H: tl.constexpr,
          CX: tl.constexpr, NY: tl.constexpr, K: tl.constexpr, BK: tl.constexpr):
    """The gated model's update from its last hidden layer h2: W (K x 128) gives the candidate and the gate logits of
    the state columns 0 to 63, interleaved (column 2j, 2j + 1), and Wh (K x 32) those of the columns 64 to 79."""
    n = tl.minimum(tl.load(count + t), cap)
    if tl.program_id(0) * M < n:
        r = (tl.program_id(0) * M + tl.arange(0, M)).to(tl.int64)  # rows of h2
        live = r < n
        c = tl.load(cells + r, mask=live, other=0)
        cg = tl.zeros([M, 128], dtype=tl.float32)
        cgh = tl.zeros([M, 32], dtype=tl.float32)
        for k in range(0, K, BK):
            kk = k + tl.arange(0, BK)
            a = tl.load(h2 + r[:, None] * K + kk[None, :], mask=live[:, None], other=0.0)
            cg = tl.dot(a, tl.load(W + kk[:, None] * 128 + tl.arange(0, 128)[None, :]), cg)
            cgh = tl.dot(a, tl.load(Wh + kk[:, None] * 32 + tl.arange(0, 32)[None, :]), cgh)
        lo, glo = tl.split(tl.reshape(cg + tl.load(b + tl.arange(0, 128))[None, :], [M, 64, 2]))
        hi, ghi = tl.split(tl.reshape(cgh + tl.load(bh + tl.arange(0, 32))[None, :], [M, 16, 2]))
        lo = _renew(X, tl.reshape(lo, [M, 8, S]), tl.reshape(glo, [M, 8, S]), c, live, key, sigma, 0, 8, S, H, CX, True)
        hi = _renew(X, tl.reshape(hi, [M, 2, S]), tl.reshape(ghi, [M, 2, S]), c, live, key, sigma, 64, 2, S, H, CX, True)
        _finish(lo, hi, c, live, m, ux, Wp, M, S, NY)


@triton.jit
def _finish(lo, hi, c, live, m, ux, Wp, M: tl.constexpr, S: tl.constexpr, NY: tl.constexpr):
    """From the new rows [lo | hi] of the cells c: their margins into m, their value projections into ux."""
    n16, n64, ny = tl.arange(0, 16), tl.arange(0, 64), tl.arange(0, NY)
    j = tl.arange(0, 8)[:, None] * S + tl.arange(0, S)[None, :]
    sign = tl.where(j == 0, 1.0, tl.where(j == 1, -1.0, 0.0))
    tl.store(m + c, tl.sum(tl.sum(lo * sign[None, :, :], axis=2), axis=1), mask=live)  # margin h_0 - h_1
    out = tl.dot(tl.reshape(lo, [M, 64]).to(tl.float16), tl.load(Wp + n64[:, None] * NY + ny[None, :]))
    out = tl.dot(tl.reshape(hi, [M, 16]).to(tl.float16), tl.load(Wp + (64 + n16)[:, None] * NY + ny[None, :]), out)
    tl.store(ux + c[:, None] * NY + ny[None, :], out.to(tl.float16), mask=live[:, None])


@triton.jit(do_not_specialize=['n', 'key'])
def _init(X, m, ux, a, bc, Wp, n, key, M: tl.constexpr, S: tl.constexpr, H: tl.constexpr, CX: tl.constexpr, CA: tl.constexpr,
          NY: tl.constexpr):
    """The initial X = [h | a | 0] of the n cells, M per program, with their margins m and value projections ux: h is
    normal, projected onto the unit-norm groups, as NCA.init, and a is the input slice of each cell's base cell."""
    c = (tl.program_id(0) * M + tl.arange(0, M)).to(tl.int64)
    live = c < n
    j0 = tl.arange(0, 8)[:, None] * S + tl.arange(0, S)[None, :]
    j1 = 64 + tl.arange(0, 2)[:, None] * S + tl.arange(0, S)[None, :]
    lo = _normal(c, key, 1.0, 0, 8, S, H)
    lo = lo / tl.maximum(tl.sqrt(tl.sum(lo * lo, axis=2)), 1e-12)[:, :, None]
    hi = _normal(c, key, 1.0, 64, 2, S, H)
    hi = hi / tl.maximum(tl.sqrt(tl.sum(hi * hi, axis=2)), 1e-12)[:, :, None]
    ja = (j1 - H)[None, :, :]  # the column of a, where there is one
    av = tl.load(a + tl.load(bc + c, mask=live, other=0)[:, None, None] * CA + ja, mask=live[:, None, None] & (ja >= 0) & (ja < CA), other=0.0)
    hi = tl.where(ja < 0, hi, av)
    tl.store(X + c[:, None, None] * CX + j0[None, :, :], lo, mask=live[:, None, None])
    tl.store(X + c[:, None, None] * CX + j1[None, :, :], hi, mask=live[:, None, None])
    _finish(lo, hi, c, live, m, ux, Wp, M, S, NY)


@triton.jit(do_not_specialize=['R'])
def _collect(live, b, off, best_v, best_at, R, C: tl.constexpr):
    """One program per graph: the best of its R live rollouts, the first among equals, into best_v if it improves it,
    and where its assignment is in s_best into best_at."""
    i = tl.program_id(0)
    top = tl.load(best_v + i)
    at = i * 0 - 1
    for r0 in range(0, R, C):
        r = r0 + tl.arange(0, C)
        v = tl.load(b + tl.load(live + i * R + r, mask=r < R, other=0), mask=r < R, other=float('-inf'))
        if tl.max(v) > top:
            top = tl.max(v)
            at = tl.min(tl.where(v == top, r, R))
    if at >= 0:
        tl.store(best_v + i, top)
        tl.store(best_at + i, tl.load(off + tl.load(live + i * R + at)))


@triton.jit
def _ahead(key, b, u, live, q0, R, r, LESS: tl.constexpr, C: tl.constexpr):
    """For the rollouts r (a block) of the R live ones from q0 on: how many of those with the same key come ahead of
    each, by best value, then u, then position (and, with LESS, how many have a smaller key)."""
    k1, u1 = tl.load(key + q0 + r, mask=r < R, other=0), tl.load(u + q0 + r, mask=r < R, other=0.0)
    b1 = tl.load(b + tl.load(live + q0 + r, mask=r < R, other=0), mask=r < R, other=0.0)
    n = tl.zeros([C], dtype=tl.int32)
    for r0 in range(0, R, C):
        r2 = r0 + tl.arange(0, C)
        k2, u2 = tl.load(key + q0 + r2, mask=r2 < R, other=0), tl.load(u + q0 + r2, mask=r2 < R, other=0.0)
        b2 = tl.load(b + tl.load(live + q0 + r2, mask=r2 < R, other=0), mask=r2 < R, other=0.0)
        tie = (u2[None, :] < u1[:, None]) | ((u2[None, :] == u1[:, None]) & (r2[None, :] < r[:, None]))
        ahead = (k2[None, :] == k1[:, None]) & ((b2[None, :] > b1[:, None]) | ((b2[None, :] == b1[:, None]) & tie))
        if LESS:
            ahead = ahead | (k2[None, :] < k1[:, None])
        n += tl.sum((ahead & (r2 < R)[None, :]).to(tl.int32), axis=1)
    return n


@triton.jit(do_not_specialize=['R', 'R2'])
def _halve(m, anchors, u, live, b, off, kept, code, rank, pos, R, R2, A: tl.constexpr, AP: tl.constexpr, SYM: tl.constexpr,
           C: tl.constexpr):
    """One program per graph: ncaco.solve.halve on its R live rollouts (u breaks the ties). The niche of a rollout is its
    anchor key (sign-canonical with SYM) as an integer, code. The rollouts are ranked within their niche by best value,
    and the R2 first by (rank, best value) are kept: their slots go to kept in that order, and pos is the place of
    every rollout in it. One warp, so that each loop reads what the one before wrote."""
    i = tl.program_id(0)
    q0 = i * R
    ja = tl.arange(0, AP)
    a = tl.load(anchors + i * A + ja, mask=ja < A, other=0)
    for r0 in range(0, R, C):
        r = r0 + tl.arange(0, C)
        o = tl.load(off + tl.load(live + q0 + r, mask=r < R, other=0), mask=r < R, other=0)
        key = tl.load(m + o[:, None] + a[None, :], mask=(r < R)[:, None], other=0.0) >= 0
        if SYM:
            key = key == (tl.load(m + o + tl.load(anchors + i * A), mask=r < R, other=0.0) >= 0)[:, None]
        tl.store(code + q0 + r, tl.sum((key & (ja < A)[None, :]).to(tl.int64) << ja[None, :], axis=1), mask=r < R)
    for r0 in range(0, R, C):
        r = r0 + tl.arange(0, C)
        tl.store(rank + q0 + r, _ahead(code, b, u, live, q0, R, r, False, C), mask=r < R)
    for r0 in range(0, R, C):
        r = r0 + tl.arange(0, C)
        p = _ahead(rank, b, u, live, q0, R, r, True, C)
        tl.store(pos + q0 + r, p, mask=r < R)
        tl.store(kept + i * R2 + p, tl.load(live + q0 + r, mask=r < R, other=0), mask=(r < R) & (p < R2))


@triton.jit(do_not_specialize=['R2'])
def _drop(m, off, n_t, live, pos, R2, BLOCK: tl.constexpr):
    """One program per live rollout: if the halving dropped it (pos >= R2), margin inf for its cells, which never fire
    again."""
    q = tl.program_id(0)
    if tl.load(pos + q) >= R2:
        r = tl.load(live + q)
        n0 = tl.load(off + r)
        n1 = n0 + tl.load(n_t + r)
        for i in range(n0, n1, BLOCK):
            o = i + tl.arange(0, BLOCK)
            tl.store(m + o, tl.full([BLOCK], float('inf'), dtype=tl.float32), mask=o < n1)


@triton.jit
def _cut_best(m, src, dst, w, eoff, m_t, W, boff, live, g, off, n_t, b, s_best, BLOCK: tl.constexpr):
    """One program per live rollout: b and s_best become the best cut and assignment visited, given the margins m of the
    current states."""
    r = tl.load(live + tl.program_id(0))
    gr = tl.load(g + r)
    n0 = tl.load(off + r)
    shift = n0 - tl.load(boff + gr)
    start = tl.load(eoff + gr)
    end = start + tl.load(m_t + gr)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(start, end, BLOCK):  # the undirected edges of this rollout's graph
        o = i + tl.arange(0, BLOCK)
        mask = o < end
        u = tl.load(src + o, mask=mask, other=0) + shift
        v = tl.load(dst + o, mask=mask, other=0) + shift
        su = tl.where(tl.load(m + u, mask=mask, other=0.0) >= 0, 1.0, -1.0)
        sv = tl.where(tl.load(m + v, mask=mask, other=0.0) >= 0, 1.0, -1.0)
        acc += tl.where(mask, tl.load(w + o, mask=mask, other=0.0) * su * sv, 0.0)
    c = (tl.load(W + gr) - tl.sum(acc)) / 2
    if c > tl.load(b + r):
        tl.store(b + r, c)
        n1 = n0 + tl.load(n_t + r)
        for i in range(n0, n1, BLOCK):  # copy its decoded assignment
            o = i + tl.arange(0, BLOCK)
            mask = o < n1
            tl.store(s_best + o, tl.where(tl.load(m + o, mask=mask, other=0.0) >= 0, 1.0, -1.0), mask=mask)


@triton.jit(do_not_specialize=['t'])
def _size_best(m, src, dst, eoff, m_t, boff, live, g, off, n_t, dom, t, b, s_best, BLOCK: tl.constexpr, MIS: tl.constexpr):
    """The same for the dominating set, as mds.track: the value is minus the size of S plus its undominated vertices;
    with MIS, as mis.track: the size of S minus its vertices with a neighbor in S. The program marks the vertices that
    have a neighbor in S, then counts, with a barrier in between."""
    r = tl.load(live + tl.program_id(0))
    gr = tl.load(g + r)
    n0 = tl.load(off + r)
    n1 = n0 + tl.load(n_t + r)
    shift = n0 - tl.load(boff + gr)
    start = tl.load(eoff + gr)
    end = start + tl.load(m_t + gr)
    for i in range(start, end, BLOCK):  # mark the vertices with a neighbor in S = {m >= 0} with the step number
        o = i + tl.arange(0, BLOCK)
        mask = o < end
        u = tl.load(src + o, mask=mask, other=0) + shift
        v = tl.load(dst + o, mask=mask, other=0) + shift
        tl.store(dom + v, t, mask=mask & (tl.load(m + u, mask=mask, other=-1.0) >= 0))
        tl.store(dom + u, t, mask=mask & (tl.load(m + v, mask=mask, other=-1.0) >= 0))
    tl.debug_barrier()  # every warp has marked its edges
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(n0, n1, BLOCK):
        o = i + tl.arange(0, BLOCK)
        mask = o < n1
        inset = tl.load(m + o, mask=mask, other=-1.0) >= 0
        alone = tl.load(dom + o, mask=mask, other=0) != t
        own = (inset & alone) if MIS else (inset | alone)  # the independent set, or S and its undominated vertices
        acc += tl.where(mask & own, 1.0, 0.0)
    c = tl.sum(acc) if MIS else -tl.sum(acc)
    if c > tl.load(b + r):
        tl.store(b + r, c)
        for i in range(n0, n1, BLOCK):  # copy its decoded assignment
            o = i + tl.arange(0, BLOCK)
            mask = o < n1
            tl.store(s_best + o, tl.where(tl.load(m + o, mask=mask, other=0.0) >= 0, 1.0, -1.0), mask=mask)


@triton.jit(do_not_specialize=['key'])
def _destroy(X, m, hit, src, rowptr, bc, key, q, CX: tl.constexpr, H: tl.constexpr, S: tl.constexpr, GP: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    if tl.load(m + i) < 1e30:  # not a cell of a dropped rollout
        b = tl.load(bc + i)
        start = tl.load(rowptr + b)
        end = tl.load(rowptr + b + 1)
        shift = i - b
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for e in range(start, end, BLOCK):  # is a neighbor a seed
            o = e + tl.arange(0, BLOCK)
            mask = o < end
            j = tl.load(src + o, mask=mask, other=0) + shift
            acc += tl.where(mask & ((_hash((j ^ key).to(tl.uint32)) >> 8).to(tl.float32) * (1.0 / 16777216.0) < q), 1.0, 0.0)
        if ((_hash((i ^ key).to(tl.uint32)) >> 8).to(tl.float32) * (1.0 / 16777216.0) < q) | (tl.sum(acc) > 0):
            j = tl.arange(0, GP)[:, None] * S + tl.arange(0, S)[None, :]  # a fresh state, as NCA.init
            h = _hash(((i * H + j) ^ (key + 0x51ed270b)).to(tl.uint32))
            u1 = ((h >> 8).to(tl.float32) + 1.0) * (1.0 / 16777216.0)
            u2 = (_hash(h + 0x9e3779b9) >> 8).to(tl.float32) * (1.0 / 16777216.0)
            v = tl.sqrt(-2.0 * tl.log(u1)) * tl.cos(6.283185307179586 * u2)
            v = v / tl.maximum(tl.sqrt(tl.sum(v * v, axis=1)), 1e-12)[:, None]
            tl.store(X + i * CX + j, v, mask=j < H)
            tl.store(m + i, tl.sum(tl.where(j == 0, v, 0.0)) - tl.sum(tl.where(j == 1, v, 0.0)))
            tl.store(hit + i, 1)


def destroy(model, P, X, m, ux, src, rowptr, bc, key, q):
    """In place: the cells of the radius-1 balls around random seeds (each cell is one with probability q) get a fresh
    state, as the destroy step of training does to pooled states."""
    hit = torch.zeros(len(m), dtype=torch.uint8, device=m.device)
    _destroy[(len(m),)](X, m, hit, src, rowptr, bc, key, q, CX=CX, H=model.c_mut, S=model.group,
                        GP=triton.next_power_of_2(model.c_mut // model.group), BLOCK=16, num_warps=1)
    hit = hit.nonzero()[:, 0]
    ux.index_copy_(0, hit, X[hit].half() @ P.Wp)


def csr(bg, *per_edge):
    """Edges sorted by destination: sources and row pointers (int32), and the given per-edge tensors in that order."""
    perm = torch.argsort(bg.dst, stable=True)
    rowptr = torch.zeros(bg.n + 1, dtype=torch.int32, device=bg.dst.device)
    rowptr[1:] = torch.bincount(bg.dst, minlength=bg.n).cumsum(0)
    return (bg.src[perm].int(), rowptr, *(x[perm].contiguous() for x in per_edge))


@functools.lru_cache(maxsize=8)  # once per model, whose weights must not change afterwards
def weights(model):
    """The model's matrices in the layouts of this file, FP16 and transposed for the matmuls: Wp (value projections,
    CX x 128), W1 (208 x 256), W2, W3 (256 x CX, zero past the state columns) and the biases."""
    W = torch.cat([U.weight for U in model.U])  # over x = [a | h], row head * d_y + d
    C, H = W.shape[1], model.c_mut
    cols = torch.cat([torch.arange(C - H, C), torch.arange(C - H)]).to(W.device)  # [h | a]
    rows = torch.arange(len(W), device=W.device).view(len(model.U), -1).T.reshape(-1)  # row d * 4 + head
    Wp = W.new_zeros(len(W), CX)
    Wp[:, :C] = W[rows][:, cols]
    W1, b1, W2, b2, W3, b3 = (q for lin in (model.f[0], model.f[2], model.f[4]) for q in (lin.weight, lin.bias))
    if model.gated:  # the layer norm's scale and shift go into the first layer
        b1 = b1 + W1 @ model.norm.bias
        W1 = W1 * model.norm.weight[None, :]
    W1n = W1.new_zeros(len(W1), CX + len(W))
    W1n[:, :C], W1n[:, CX:] = W1[:, cols], W1[:, C + rows]
    if model.field:  # the field's two columns, in the zero columns C and C + 1 of z
        W1n[:, C:C + 2] = W1[:, C + len(W):]
    W3n, b3n = W3.new_zeros(CX, W3.shape[1]), b3.new_zeros(CX)
    W3n[:H], b3n[:H] = W3[:H], b3[:H]
    t = lambda q: q.T.contiguous().half()
    P = SimpleNamespace(Wp=t(Wp), W1=t(W1n), b1=b1.half(), W2=t(W2), b2=b2.half(), W3=t(W3n), b3=b3n.half())
    if model.gated:  # candidate and gate logits interleaved: column 2j and 2j + 1, for the columns 0 to 63 and 64 to 79
        Wg, bg = W3.new_zeros(CX, W3.shape[1]), b3.new_zeros(CX)
        Wg[:H], bg[:H] = W3[H:], b3[H:]
        cg = torch.stack([W3n, Wg], 1).view(-1, W3.shape[1])  # rows c_0, g_0, c_1, g_1, ...
        bcg = torch.stack([b3n, bg], 1).view(-1)
        P.W3, P.b3, P.W3h, P.b3h = t(cg[:128]), bcg[:128].half(), t(cg[128:]), bcg[128:].half()
    return P


@torch.no_grad()
def solve(model, graphs, device, K, D, halvings, n_anchors, p_hi, p_lo, c_thr, sigma, problem=maxcut, destroy_every=0, q=0.008,
          exact=False):
    G = len(graphs)
    checkpoints = {D * (j + 1) // (halvings + 1) for j in range(halvings)}
    P = weights(model)

    base = Batch(graphs, device)
    u = torch.rand(G, max(base.sizes), device=device)  # the anchors: n_anchors random cells of each graph
    anchors = u.masked_fill_(torch.arange(u.shape[1], device=device) >= base.n_t[:, None], 2).topk(n_anchors, largest=False).indices
    # attention depends only on the edge, so once for the base graphs; with the normalized weights, for the field
    src, rowptr, om, wc = csr(base, model.attention(base), base.e[:, 0])
    M = len(base.src) // 2
    e = SimpleNamespace(src=base.src[:M].int(), dst=base.dst[:M].int(), w=base.w[:M].contiguous())  # each undirected edge once
    seed = random.getrandbits(31)
    g = torch.arange(G, device=device).repeat_interleave(K)  # the graph of each rollout
    live, R = torch.arange(G * K, dtype=torch.int32, device=device), K  # the live rollouts, graph by graph: R of each graph
    n_t = base.n_t[g]
    off = n_t.cumsum(0) - n_t
    N = K * base.n
    bc = ranges(base.off[g], n_t, N).int()  # the base cell of each cell
    X, m = torch.empty(N, CX, device=device), torch.empty(N, device=device)
    ux = torch.empty(N, P.Wp.shape[1], device=device, dtype=torch.half)
    _init[(triton.cdiv(N, 64),)](X, m, ux, base.a, bc, P.Wp, N, seed, M=64, S=model.group, H=model.c_mut, CX=CX, CA=base.a.shape[1],
                                 NY=ux.shape[1], num_warps=4)
    b = torch.full((len(g),), -math.inf, device=device)
    best_v = torch.full((G,), -math.inf, device=device)  # the best value of each graph, and where its assignment is in s_best
    best_at = torch.zeros(G, dtype=torch.long, device=device)
    code, rank, pos = (torch.empty(len(g), dtype=dt, device=device) for dt in (torch.long, torch.int32, torch.int32))  # for the halvings
    s_best = torch.zeros(N, device=device)
    idx, count = torch.zeros(N, dtype=torch.long, device=device), torch.zeros(D + 1, dtype=torch.int32, device=device)
    z = torch.empty(N, CX + ux.shape[1], device=device, dtype=torch.half)  # the MLP input of the firing cells, by rank in idx
    fire = Launch(_fire, m, idx, count, 0, N, 0, 1 / model.tau, math.log(c_thr / (1 - c_thr)), p_lo, p_hi, BLOCK=1024)
    perceive = Launch(_perceive, X, ux, om, src, rowptr, bc, idx, z, m, wc, 1 / model.tau, CX=CX, CXP=triton.next_power_of_2(CX),
                      D=ux.shape[1] // 4, E=8, FC=model.U[0].in_features, FIELD=model.field, NORM=model.gated,
                      NR=model.f[0].in_features, num_warps=1)
    kw = dict(M=64, S=model.group, H=model.c_mut, CX=CX, NY=ux.shape[1], num_warps=4)
    if model.gated:
        h = torch.empty(N, len(P.b1), device=device, dtype=torch.half)
        hidden = Launch(_hidden, z, P.W1, P.b1, P.W2, P.b2, h, count, 0, 0, M=64, ZW=z.shape[1], HW=len(P.b1), PW=32, num_warps=4)
        update = Launch(_tail, h, P.W3, P.b3, P.W3h, P.b3h, P.Wp, X, m, ux, idx, count, 0, 0, 0, sigma, K=h.shape[1], BK=64, **kw)
    else:
        update = Launch(_block, z, P.W1, P.b1, P.W2, P.b2, P.W3, P.b3, P.Wp, X, m, ux, idx, count, 0, 0, 0, sigma, ZW=z.shape[1],
                        HW=len(P.b1), PW=32, **kw)
    if problem.NAME == 'cut':
        track = Launch(_cut_best, m, e.src, e.dst, e.w, base.eoff, base.m_t, base.W, base.off, live, g, off, n_t, b, s_best, BLOCK=256)
    else:
        dom = torch.zeros(N, dtype=torch.int32, device=device)  # the last step each vertex had a neighbor in S
        track = Launch(_size_best, m, e.src, e.dst, base.eoff, base.m_t, base.off, live, g, off, n_t, dom, 0, b, s_best, BLOCK=256,
                       MIS=problem.NAME == 'mis')
    cap, read, due = 0, 0, 1  # the kernels are launched for cap firing cells; the last step whose count was read, and the next one
    for t in range(1, D + 1):
        key = (seed ^ (t * 0x9e3779b1)) & 0x7fffffff
        fire(triton.cdiv(N, 1024), t=t, key=key)  # the firing cells are idx[:count[t]]
        if t >= due or t == D:  # the host sync: the counts since the last one
            c = count[read + 1:t + 1].tolist()
            if max(c[:-1], default=0) > cap:  # cells were left out (the firing rate jumped): again, reading every count
                return solve(model, graphs, device, K, D, halvings, n_anchors, p_hi, p_lo, c_thr, sigma, problem, destroy_every, q, True)
            cap, read, due = min(N, c[-1] + c[-1] // 32 + 256), t, t + (1 if exact else 8)
        perceive(cap)
        if model.gated:
            hidden(triton.cdiv(cap, 64), t=t, cap=cap)
        update(triton.cdiv(cap, 64), t=t, cap=cap, key=key ^ 0x2545f491)
        track(G * R, live=live, **({'t': t} if problem.NAME != 'cut' else {}))
        if destroy_every and t % destroy_every == 0 and t <= D - destroy_every:
            destroy(model, P, X, m, ux, src, rowptr, bc, key ^ 0x3c6ef372, q)
            due = t + 1  # more cells fire after it

        if t in checkpoints or t == D:
            _collect[(G,)](live, b, off, best_v, best_at, R, C=16, num_warps=1)
        if t in checkpoints:
            kept = torch.empty(G * ((R + 1) // 2), dtype=torch.int32, device=device)
            _halve[(G,)](m, anchors, torch.rand(G * R, device=device), live, b, off, kept, code, rank, pos, R, (R + 1) // 2, A=n_anchors,
                         AP=triton.next_power_of_2(n_anchors), SYM=problem.SYMMETRIC, C=16, num_warps=1)
            _drop[(G * R,)](m, off, n_t, live, pos, (R + 1) // 2, BLOCK=256, num_warps=1)
            live, R, due = kept, (R + 1) // 2, t + 1  # half as many cells fire from now on
    return list(zip(best_v.tolist(), s_best[ranges(best_at, base.n_t, base.n)].split(base.sizes)))
