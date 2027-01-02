import numpy as np


def solve(P, M, grid, coords, steps, dt):
    P64 = np.asarray(P, dtype=np.float64)
    M64 = np.asarray(M, dtype=np.float64)
    cur_grid = np.array(grid, dtype=np.float64, copy=True)
    coords_arr = np.asarray(coords, dtype=np.intp)

    N, D = P64.shape
    scale = np.sqrt(float(D))

    scores = (P64 @ M64) @ P64.T / scale
    scores = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    attn = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    U = attn @ P64
    energy = np.sum(U * U, axis=1)

    if N > 0:
        np.add.at(cur_grid, (coords_arr[:, 0], coords_arr[:, 1]), energy)

    dt64 = float(dt)
    for _ in range(int(steps)):
        lap = (
            np.roll(cur_grid, 1, axis=0)
            + np.roll(cur_grid, -1, axis=0)
            + np.roll(cur_grid, 1, axis=1)
            + np.roll(cur_grid, -1, axis=1)
            - 4.0 * cur_grid
        )
        rhs = 0.2 * lap - 0.1 * np.tanh(cur_grid) + 0.05 * np.sin(cur_grid)
        cur_grid = cur_grid + dt64 * rhs

    return cur_grid, np.asarray(energy, dtype=np.float64)
