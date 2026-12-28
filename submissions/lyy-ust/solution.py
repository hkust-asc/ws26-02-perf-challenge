"""
Replace the call to legacy_sim.solve with your implementation.
Return NumPy float64 arrays: final_grid (H, W) and energy (N,).
Compare against the FP64 reference with rtol=1e-5 and atol=1e-6.
"""


import math
import numpy as np
import torch


@torch.no_grad()
def solve(P, M, grid, coords, steps, dt):

    device = torch.device("cuda")
    dtype = torch.float64

    N, D = P.shape

    # Transfer inputs from CPU to GPU
    p = torch.as_tensor(P, dtype=dtype, device=device)
    m = torch.as_tensor(M, dtype=dtype, device=device)

    # ==============================
    # Stage 1: Particle energy
    # ==============================

    q = p @ m

    energy = torch.empty(
        N, dtype=dtype, device=device
    )

    block = max(
        1,
        min(N, (256 * 1024**2) // (8 * max(N, 1)))
    )

    for start in range(0, N, block):

        end = min(start + block, N)

        scores = q[start:end] @ p.T
        scores /= math.sqrt(D)

        weights = torch.softmax(scores, dim=1)

        u = weights @ p

        energy[start:end] = torch.sum(u * u, dim=1)

    # ==============================
    # Stage 2: Scatter add
    # ==============================

    # Keep accumulation order consistent with
    # the reference by using NumPy on CPU.

    energy_np = energy.cpu().numpy()

    current_np = grid.copy()

    np.add.at(
        current_np,
        (coords[:, 0], coords[:, 1]),
        energy_np
    )

    current = torch.as_tensor(
        current_np,
        dtype=dtype,
        device=device
    )

    # ==============================
    # Stage 3: Periodic stencil
    # ==============================

    for _ in range(steps):

        lap = (
            torch.roll(current, 1, dims=0)
            + torch.roll(current, -1, dims=0)
            + torch.roll(current, 1, dims=1)
            + torch.roll(current, -1, dims=1)
            - 4.0 * current
        )

        rhs = (
            0.2 * lap
            - 0.1 * torch.tanh(current)
            + 0.05 * torch.sin(current)
        )

        current = current + dt * rhs

    # Return NumPy float64 arrays
    final_grid = current.cpu().numpy()

    return final_grid, energy_np
