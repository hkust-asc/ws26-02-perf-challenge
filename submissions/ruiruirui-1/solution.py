"""
Operation LegacyFlow - optimized implementation of ``solve``.

The three stages are kept in float64:
  1. Metric attention: batched matrix products + row-wise stable softmax.
  2. Particle-to-grid scatter-add that preserves duplicate coordinates.
  3. Periodic reaction-diffusion, vectorized over the complete grid.

When PyTorch with CUDA is available, all three stages run on the GPU.
The NumPy path is a fully functional fallback for the CPU-only module.
"""

from __future__ import annotations

import math

import numpy as np

try:
    import torch
except ImportError:  # python/3.12-sci intentionally has no PyTorch
    torch = None


_USE_CUDA = torch is not None and torch.cuda.is_available()


def _solve_torch(P, M, grid, coords, steps, dt):
    """CUDA implementation (all arithmetic and outputs are float64)."""
    device = torch.device("cuda")

    p = torch.as_tensor(np.ascontiguousarray(P), dtype=torch.float64, device=device)
    m = torch.as_tensor(np.ascontiguousarray(M), dtype=torch.float64, device=device)
    cur = torch.as_tensor(np.ascontiguousarray(grid), dtype=torch.float64, device=device)

    n, d = p.shape
    h, w = cur.shape

    if n:
        # S = P M P^T / sqrt(D).  Parenthesization keeps the first product N x D.
        scores = torch.mm(torch.mm(p, m), p.transpose(0, 1))
        scores.div_(math.sqrt(float(d)))

        # Numerically stable row-wise softmax, in place to limit peak memory.
        scores.sub_(scores.amax(dim=1, keepdim=True))
        scores.exp_()
        scores.div_(scores.sum(dim=1, keepdim=True))

        # U = A P; energy[i] = ||U[i]||_2^2.
        projected = torch.mm(scores, p)
        energy = projected.square().sum(dim=1)

        # Flatten coordinates on the host, then scatter-add on the GPU.  Unlike
        # an indexed assignment, index_add_ accumulates every duplicate hit.
        c = np.asarray(coords, dtype=np.int64)
        flat_index_np = np.ascontiguousarray(c[:, 0] * np.int64(w) + c[:, 1])
        flat_index = torch.as_tensor(flat_index_np, dtype=torch.long, device=device)
        cur.view(-1).index_add_(0, flat_index, energy)
    else:
        energy = torch.empty((0,), dtype=torch.float64, device=device)

    # Periodic five-point reaction-diffusion.  torch.roll implements the
    # wraparound at opposite edges; separate output buffers preserve the
    # synchronous (Jacobi) update from the reference.
    dt_f = float(dt)
    for _ in range(int(steps)):
        up = torch.roll(cur, 1, dims=0)
        down = torch.roll(cur, -1, dims=0)
        left = torch.roll(cur, 1, dims=1)
        right = torch.roll(cur, -1, dims=1)
        lap = up + down + left + right - 4.0 * cur
        rhs = 0.2 * lap - 0.1 * torch.tanh(cur) + 0.05 * torch.sin(cur)
        cur = cur + dt_f * rhs

    final_grid = cur.detach().cpu().numpy()
    energy_out = energy.detach().cpu().numpy()
    return np.asarray(final_grid, dtype=np.float64), np.asarray(energy_out, dtype=np.float64)


def _solve_numpy(P, M, grid, coords, steps, dt):
    """Vectorized NumPy fallback (no GPU or PyTorch required)."""
    p = np.asarray(P, dtype=np.float64)
    m = np.asarray(M, dtype=np.float64)
    coords = np.asarray(coords, dtype=np.int64)

    n, d = p.shape
    if n:
        # Compute in two BLAS GEMMs; never materialize the four-loop scalar sum.
        scores = (p @ m) @ p.T
        scores /= math.sqrt(float(d))

        # Stable softmax, with in-place ufuncs to keep memory overhead low.
        scores -= scores.max(axis=1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=1, keepdims=True)

        projected = scores @ p
        np.square(projected, out=projected)
        energy = projected.sum(axis=1, dtype=np.float64)
        del scores, projected
    else:
        energy = np.empty((0,), dtype=np.float64)

    # Make a private, C-contiguous grid: input arrays must not be mutated.
    current = np.array(grid, dtype=np.float64, copy=True, order="C")
    h, w = current.shape

    if n:
        flat_index = coords[:, 0] * np.int64(w) + coords[:, 1]
        additions = np.bincount(flat_index, weights=energy, minlength=h * w)
        current += additions.reshape(h, w)

    # Reusable padded grid and work buffers.  The halo stores periodic ghost
    # cells; corners are never read by a five-point stencil.
    steps_i = int(steps)
    if steps_i > 0:
        padded = np.empty((h + 2, w + 2), dtype=np.float64)
        nxt = np.empty_like(current)
        lap = np.empty_like(current)
        dt_f = float(dt)

        for _ in range(steps_i):
            padded[1:-1, 1:-1] = current
            padded[0, 1:-1] = current[-1, :]
            padded[-1, 1:-1] = current[0, :]
            padded[1:-1, 0] = current[:, -1]
            padded[1:-1, -1] = current[:, 0]

            # lap = up + down + left + right - 4 * center
            np.add(padded[0:h, 1:w + 1], padded[2:h + 2, 1:w + 1], out=lap)
            np.add(lap, padded[1:h + 1, 0:w], out=lap)
            np.add(lap, padded[1:h + 1, 2:w + 2], out=lap)
            np.multiply(current, 4.0, out=nxt)
            np.subtract(lap, nxt, out=lap)

            # rhs = 0.2*lap - 0.1*tanh(center) + 0.05*sin(center)
            np.multiply(lap, 0.2, out=nxt)
            np.tanh(current, out=lap)
            np.multiply(lap, 0.1, out=lap)
            np.subtract(nxt, lap, out=nxt)
            np.sin(current, out=lap)
            np.multiply(lap, 0.05, out=lap)
            np.add(nxt, lap, out=nxt)

            # next = center + dt * rhs
            np.multiply(nxt, dt_f, out=nxt)
            np.add(nxt, current, out=nxt)
            current, nxt = nxt, current

    return np.asarray(current, dtype=np.float64), np.asarray(energy, dtype=np.float64)


def solve(P, M, grid, coords, steps, dt):
    """Run the coupled particle-field simulation and return (grid, energy)."""
    if _USE_CUDA:
        return _solve_torch(P, M, grid, coords, steps, dt)
    return _solve_numpy(P, M, grid, coords, steps, dt)
