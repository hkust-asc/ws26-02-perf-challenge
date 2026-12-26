"""
Replace the call to legacy_sim.solve with your implementation.
Return NumPy float64 arrays: final_grid (H, W) and energy (N,).
Compare against the FP64 reference with rtol=1e-5 and atol=1e-6.
"""

import legacy_sim


def solve(P, M, grid, coords, steps, dt):
    return legacy_sim.solve(P, M, grid, coords, steps, dt)
