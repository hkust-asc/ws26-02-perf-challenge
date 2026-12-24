"""LegacyFlow solution: FP64 PyTorch on one CUDA GPU.

solve(P, M, grid, coords, steps, dt) -> (final_grid, energy), both float64 NumPy arrays.
  Stage 1, attention:  energy_i = || softmax(P_i M P^T / sqrt(D)) P ||^2
  Stage 2, scatter:    grid[r, c] += energy_i for every particle i at (r, c), duplicates add up
  Stage 3, stencil:    steps x  c += dt * (0.2 * laplacian(c) - 0.1 tanh(c) + 0.05 sin(c)), periodic
The grid upload runs on a side stream while attention computes.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

DEV = torch.device("cuda")
ATTN_CHUNK_BYTES = 512 << 20
SIDE = torch.cuda.Stream()


def softmax_rows(S):
    S -= S.amax(dim=1, keepdim=True)
    S.exp_()
    S /= S.sum(dim=1, keepdim=True)
    return S

def energy_torch(P, M):
    D = P.shape[1]
    S = ((P @ M) / math.sqrt(D)) @ P.T
    U = softmax_rows(S) @ P
    return (U * U).sum(dim=1)

def scatter_add(g, coords, energy):
    W = g.shape[1]
    g.view(-1).index_add_(0, coords[:, 0] * W + coords[:, 1], energy)

def stencil_torch(g, steps, dt):
    for _ in range(steps):
        lap = g.roll(1, 0) + g.roll(-1, 0) + g.roll(1, 1) + g.roll(-1, 1) - 4.0 * g
        g = g + dt * (0.2 * lap - 0.1 * torch.tanh(g) + 0.05 * torch.sin(g))
    return g


def energy_chunked(P, M):
    N, D = P.shape
    Q = (P @ M) * (1.0 / math.sqrt(D))
    rows = max(1, min(N, ATTN_CHUNK_BYTES // (8 * N)))
    out = torch.empty(N, dtype=torch.float64, device=P.device)
    for s in range(0, N, rows):
        U = softmax_rows(Q[s:s + rows] @ P.T) @ P
        out[s:s + rows] = (U * U).sum(1)
    return out

def energy_sdpa32(P, M):
    D = P.shape[1]
    q = (P @ M).float()[None]
    k = P.float()[None]
    U = F.scaled_dot_product_attention(q, k, k, scale=1.0 / math.sqrt(D))[0]
    return (U * U).sum(1).double()

def upload_on_side_stream(grid, coords):
    main = torch.cuda.current_stream()
    with torch.cuda.stream(SIDE):
        g = torch.from_numpy(grid).to(DEV, non_blocking=True)
        idx = torch.from_numpy(coords).to(DEV, non_blocking=True)
    main.wait_stream(SIDE)
    g.record_stream(main)
    idx.record_stream(main)
    return g, idx


def run_energy(P, M):
    return energy_chunked(P, M)

def run_stencil(g, steps, dt):
    return stencil_torch(g, steps, dt)


def solve(P, M, grid, coords, steps, dt):
    P = np.ascontiguousarray(P, dtype=np.float64)
    M = np.ascontiguousarray(M, dtype=np.float64)
    grid = np.ascontiguousarray(grid, dtype=np.float64)
    coords = np.ascontiguousarray(coords, dtype=np.int64)

    Pd = torch.from_numpy(P).to(DEV)
    Md = torch.from_numpy(M).to(DEV)
    energy = run_energy(Pd, Md)                     # queued on the main stream
    g, idx = upload_on_side_stream(grid, coords)    # copies overlap with attention

    scatter_add(g, idx, energy)
    g = run_stencil(g, int(steps), float(dt))
    return g.cpu().numpy(), energy.cpu().numpy()
