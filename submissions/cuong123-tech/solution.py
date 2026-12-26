"""
LegacyFlow solver: PyTorch CUDA FP64 on GPU, NumPy fallback on CPU.
"""

import numpy as np
import torch


def _solve_numpy(P, M, grid, coords, steps, dt):
    scale = np.sqrt(float(P.shape[1]))
    scores = (P @ M @ P.T) / scale
    row_max = np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(scores - row_max)
    attn = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    U = attn @ P
    energy = np.sum(U * U, axis=1)

    current = grid.copy()
    np.add.at(current, (coords[:, 0], coords[:, 1]), energy)

    steps = int(steps)
    if steps <= 0:
        return current, energy

    dt = float(dt)
    for _ in range(steps):
        up = np.roll(current, 1, axis=0)
        down = np.roll(current, -1, axis=0)
        left = np.roll(current, 1, axis=1)
        right = np.roll(current, -1, axis=1)
        lap = up + down + left + right - 4.0 * current
        rhs = 0.2 * lap - 0.1 * np.tanh(current) + 0.05 * np.sin(current)
        current = current + dt * rhs
    return current, energy


def solve(P, M, grid, coords, steps, dt):
    if not torch.cuda.is_available():
        P = np.asarray(P, dtype=np.float64, order="C")
        M = np.asarray(M, dtype=np.float64, order="C")
        grid = np.asarray(grid, dtype=np.float64, order="C")
        coords = np.asarray(coords, dtype=np.int64, order="C")
        return _solve_numpy(P, M, grid, coords, steps, dt)

    dev = torch.device("cuda")
    P_t = torch.as_tensor(P, dtype=torch.float64, device=dev)
    M_t = torch.as_tensor(M, dtype=torch.float64, device=dev)
    current = torch.as_tensor(grid, dtype=torch.float64, device=dev).clone()
    coords_t = torch.as_tensor(coords, dtype=torch.int64, device=dev)

    D = P_t.shape[1]
    H, W = current.shape
    scale = float(D) ** 0.5
    scores = (P_t @ M_t @ P_t.T) / scale
    attn = torch.softmax(scores, dim=1)
    U = attn @ P_t
    energy = (U * U).sum(dim=1)

    flat_idx = coords_t[:, 0] * W + coords_t[:, 1]
    current.reshape(-1).scatter_add_(0, flat_idx, energy)

    steps = int(steps)
    if steps <= 0:
        return current.cpu().numpy(), energy.cpu().numpy()

    dt_v = float(dt)
    for _ in range(steps):
        up = torch.roll(current, 1, dims=0)
        down = torch.roll(current, -1, dims=0)
        left = torch.roll(current, 1, dims=1)
        right = torch.roll(current, -1, dims=1)
        lap = up + down + left + right - 4.0 * current
        rhs = 0.2 * lap - 0.1 * torch.tanh(current) + 0.05 * torch.sin(current)
        current.add_(rhs, alpha=dt_v)

    return current.cpu().numpy(), energy.cpu().numpy()