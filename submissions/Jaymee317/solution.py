"""
Replace the call to legacy_sim.solve with your implementation.
Return NumPy float64 arrays: final_grid (H, W) and energy (N,).
Compare against the FP64 reference with rtol=1e-5 and atol=1e-6.
"""

import legacy_sim
import math
import numpy as np
import torch


@torch.no_grad()
def solve(P, M, grid, coords, steps, dt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Move inputs to GPU in float64 to strictly match reference precision
    P_t = torch.as_tensor(P, dtype=torch.float64, device=device)
    M_t = torch.as_tensor(M, dtype=torch.float64, device=device)
    grid_t = torch.as_tensor(grid, dtype=torch.float64, device=device).clone()
    coords_t = torch.as_tensor(coords, dtype=torch.long, device=device)

    N, D = P_t.shape
    H, W = grid_t.shape

    # ------------------------------------------------------------------
    # Phase 1: Pairwise Metric Attention & Per-Particle Injection Energy
    # ------------------------------------------------------------------
    if N > 0:
        S = (P_t @ M_t) @ P_t.T / math.sqrt(float(D))
        A = torch.softmax(S, dim=-1)
        U = A @ P_t
        energy_t = torch.sum(U * U, dim=-1)

        # --------------------------------------------------------------
        # Phase 2: Particle-to-Grid Scatter-Add (duplicates accumulate)
        # --------------------------------------------------------------
        flat_indices = coords_t[:, 0] * W + coords_t[:, 1]
        grid_t.view(-1).scatter_add_(0, flat_indices, energy_t)
    else:
        energy_t = torch.empty((0,), dtype=torch.float64, device=device)

    # ------------------------------------------------------------------
    # Phase 3: Nonlinear 2D 5-Point Reaction-Diffusion (Periodic BC)
    # ------------------------------------------------------------------
    steps_int = int(steps)
    dt_f = float(dt)
    for _ in range(steps_int):
        up = torch.roll(grid_t, shifts=1, dims=0)
        down = torch.roll(grid_t, shifts=-1, dims=0)
        left = torch.roll(grid_t, shifts=1, dims=1)
        right = torch.roll(grid_t, shifts=-1, dims=1)

        lap = up + down + left + right - 4.0 * grid_t
        rhs = 0.2 * lap - 0.1 * torch.tanh(grid_t) + 0.05 * torch.sin(grid_t)
        grid_t = grid_t + dt_f * rhs

    # Return CPU NumPy float64 arrays
    final_grid = grid_t.cpu().numpy()
    energy = energy_t.cpu().numpy()
    return final_grid, energy

