"""Optimized LegacyFlow solution (NumPy, optional PyTorch CUDA fast path)."""

import math

import numpy as np

try:
    import torch as _torch

    _TORCH_DEVICE = _torch.device("cuda") if _torch.cuda.is_available() else None
except Exception:
    _torch = None
    _TORCH_DEVICE = None


def _stencil_numpy(g, steps, dt):
    if steps <= 0:
        return g
    nb = np.empty_like(g)
    tmp = np.empty_like(g)
    for _ in range(steps):
        nb[:-1, :] = g[1:, :]
        nb[-1, :] = g[0, :]
        nb[1:, :] += g[:-1, :]
        nb[0, :] += g[-1, :]
        nb[:, :-1] += g[:, 1:]
        nb[:, -1] += g[:, 0]
        nb[:, 1:] += g[:, :-1]
        nb[:, 0] += g[:, -1]

        nb *= 0.2
        np.multiply(g, 0.8, out=tmp)
        nb -= tmp
        np.sin(g, out=tmp)
        tmp *= 0.05
        nb += tmp
        np.tanh(g, out=tmp)
        tmp *= 0.1
        nb -= tmp
        nb *= dt
        nb += g
        g, nb = nb, g
    return g


def _solve_numpy(P, M, grid, coords, steps, dt):
    P = np.asarray(P, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    N, D = P.shape
    H, W = grid.shape

    g = np.array(grid, dtype=np.float64, copy=True, order="C")

    if N > 0:
        Q = P @ M
        S = Q @ P.T
        S /= math.sqrt(float(D))
        S -= S.max(axis=1, keepdims=True)
        np.exp(S, out=S)
        S /= S.sum(axis=1, keepdims=True)
        U = S @ P
        energy = np.einsum("ij,ij->i", U, U)

        flat = np.asarray(coords[:, 0], dtype=np.intp) * W
        flat += np.asarray(coords[:, 1], dtype=np.intp)
        delta = np.bincount(flat, weights=energy, minlength=H * W)
        g += delta.reshape(H, W)
    else:
        energy = np.empty(0, dtype=np.float64)

    g = _stencil_numpy(g, int(steps), float(dt))
    return np.ascontiguousarray(g, dtype=np.float64), energy


def _solve_torch(P, M, grid, coords, steps, dt):
    t = _torch
    dev = _TORCH_DEVICE
    N, D = P.shape
    H, W = grid.shape

    P_t = t.as_tensor(P, dtype=t.float64, device=dev)
    M_t = t.as_tensor(M, dtype=t.float64, device=dev)

    if N > 0:
        Q_t = P_t @ M_t
        S_t = Q_t @ P_t.t()
        S_t = S_t / math.sqrt(float(D))
        S_t = S_t - S_t.max(dim=1, keepdim=True).values
        S_t = t.exp(S_t)
        S_t = S_t / S_t.sum(dim=1, keepdim=True)
        U_t = S_t @ P_t
        energy_t = (U_t * U_t).sum(dim=1)
        energy = energy_t.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        energy_t = None
        energy = np.empty(0, dtype=np.float64)

    g = t.as_tensor(np.array(grid, dtype=np.float64, copy=True), device=dev)

    if N > 0:
        coords_t = t.as_tensor(np.ascontiguousarray(coords, dtype=np.int64), device=dev)
        idx = coords_t[:, 0] * W + coords_t[:, 1]
        delta = t.zeros(H * W, dtype=t.float64, device=dev)
        delta.index_add_(0, idx, energy_t)
        g = g + delta.view(H, W)

    dt_f = float(dt)
    for _ in range(int(steps)):
        up = t.roll(g, 1, 0)
        down = t.roll(g, -1, 0)
        left = t.roll(g, 1, 1)
        right = t.roll(g, -1, 1)
        lap = up + down + left + right - 4.0 * g
        g = g + dt_f * (0.2 * lap - 0.1 * t.tanh(g) + 0.05 * t.sin(g))

    out_grid = g.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.ascontiguousarray(out_grid), energy


def solve(P, M, grid, coords, steps, dt):
    if _TORCH_DEVICE is not None:
        return _solve_torch(P, M, grid, coords, steps, dt)
    return _solve_numpy(P, M, grid, coords, steps, dt)
