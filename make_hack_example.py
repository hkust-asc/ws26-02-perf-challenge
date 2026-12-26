#!/usr/bin/env python3
"""
Example script for crafting an adversarial ("Hack") test case within HACK_BOUNDS.
Usage:
  python3 make_hack_example.py
  python3 eval.py --verify-hack example_hack.npz --solution solution.py
"""

import numpy as np
from spec import validate_inputs_for_hack


def main():
    rng = np.random.default_rng(42)
    N, D, H, W, steps, dt = 37, 13, 19, 23, 4, 0.05

    # Large magnitude (tests softmax stability) + all particles hitting cell (0, 0) (tests scatter-add)
    P = rng.normal(0.0, 20.0, size=(N, D)).astype(np.float64)
    M = rng.normal(0.0, 8.0, size=(D, D)).astype(np.float64)
    grid = rng.uniform(-5.0, 5.0, size=(H, W)).astype(np.float64)
    coords = np.zeros((N, 2), dtype=np.int64)

    errs = validate_inputs_for_hack(P, M, grid, coords, steps, dt)
    assert not errs, f"Invalid hack case: {errs}"

    np.savez("example_hack.npz", P=P, M=M, grid=grid, coords=coords, steps=steps, dt=dt)
    print("Wrote example_hack.npz")


if __name__ == "__main__":
    main()
