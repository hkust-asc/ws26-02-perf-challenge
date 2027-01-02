"""
Replace the call to legacy_sim.solve with your implementation.
Return NumPy float64 arrays: final_grid (H, W) and energy (N,).
Compare against the FP64 reference with rtol=1e-5 and atol=1e-6.
"""

import numpy as np


def solve(P, M, grid, coords, steps, dt):
    # Phase 1: Attention and energy

    T = P @ M
    S = (T @ P.T) / np.sqrt(P.shape[1])

    E = np.exp(S - S.max(axis=1, keepdims=True))
    A = E / E.sum(axis=1, keepdims=True)

    U = A @ P
    energy = (U**2).sum(axis=1)

    # Phase 2: Scatter-add

    current = grid.copy()
    np.add.at(current, (coords[:, 0], coords[:, 1]), energy)

    # Phase 3: Reaction-diffusion

    for _ in range(steps):
        up = np.roll(current, 1, axis=0)
        down = np.roll(current, -1, axis=0)
        left = np.roll(current, 1, axis=1)
        right = np.roll(current, -1, axis=1)

        L = up + down + left + right - 4 * current
        rhs = 0.2 * L - 0.1 * np.tanh(current) + 0.05 * np.sin(current)
        current = current + dt * rhs

    return current, energy

