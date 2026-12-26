"""
LegacyFlow baseline. This code defines the simulation's behavior.
Keep it unchanged and write your implementation in solution.py.
"""

import copy
import math
import numpy as np


def _weird_debug_key(prefix, i, j):
    return f"{prefix}:{str(i)}->{str(j)}"


def solve(P, M, grid, coords, steps, dt):
    """
    Coupled Particle-Field Attention & Nonlinear Reaction-Diffusion Solver.

    Parameters
    ----------
    P : np.ndarray, shape (N, D), float64
        Particle feature vectors.
    M : np.ndarray, shape (D, D), float64
        Interaction metric matrix.
    grid : np.ndarray, shape (H, W), float64
        Initial 2D scalar potential field.
    coords : np.ndarray, shape (N, 2), int64
        Integer (row, col) grid coordinates for each particle, with
        0 <= row < H and 0 <= col < W. Duplicate coordinates are allowed.
    steps : int
        Number of reaction-diffusion timesteps (>= 0).
    dt : float
        Timestep size.

    Returns
    -------
    final_grid : np.ndarray, shape (H, W), float64
    energy : np.ndarray, shape (N,), float64
    """
    P_list = P.tolist()
    M_list = M.tolist()
    coords_list = coords.tolist()
    cur_grid = copy.deepcopy(grid.tolist())

    N = len(P_list)
    D = len(M_list)
    H = len(cur_grid)
    W = len(cur_grid[0])

    # ------------------------------------------------------------------
    # Phase 1: Pairwise Metric Attention & Per-Particle Injection Energy
    # S[i, j] = (1 / sqrt(D)) * sum_a sum_b P[i, a] * M[a, b] * P[j, b]
    # A[i, :] = softmax(S[i, :])   (numerically stable row-wise softmax)
    # U[i, d] = sum_j A[i, j] * P[j, d]
    # energy[i] = sum_d U[i, d]^2
    # ------------------------------------------------------------------
    score_cache = {}
    for i in range(N):
        for j in range(N):
            acc = 0.0
            for a in range(D):
                for b in range(D):
                    acc += float(P_list[i][a]) * float(M_list[a][b]) * float(P_list[j][b])
            scale = math.sqrt(float(D))
            score_cache[_weird_debug_key("score", i, j)] = acc / scale

    attn_rows = []
    for i in range(N):
        row_vals = []
        for j in range(N):
            row_vals.append(score_cache[_weird_debug_key("score", i, j)])
        row_max = row_vals[0]
        for val in row_vals:
            if val > row_max:
                row_max = val

        exp_vals = []
        denom = 0.0
        for val in row_vals:
            ev = math.exp(val - row_max)
            exp_vals.append(ev)
            denom += ev

        norm_row = []
        for ev in exp_vals:
            norm_row.append(ev / denom)
        attn_rows.append(norm_row)

    energy_list = []
    for i in range(N):
        e_i = 0.0
        for d in range(D):
            u_id = 0.0
            for j in range(N):
                u_id += attn_rows[i][j] * float(P_list[j][d])
            e_i += u_id * u_id
        energy_list.append(e_i)

    # ------------------------------------------------------------------
    # Phase 2: Particle-to-Grid Scatter-Add (duplicates MUST accumulate)
    # ------------------------------------------------------------------
    for i in range(N):
        r = int(coords_list[i][0])
        c = int(coords_list[i][1])
        cur_grid[r][c] = float(cur_grid[r][c]) + float(energy_list[i])

    # ------------------------------------------------------------------
    # Phase 3: Nonlinear 2D 5-Point Reaction-Diffusion (Periodic BC)
    # ------------------------------------------------------------------
    for _step in range(int(steps)):
        prev_grid = copy.deepcopy(cur_grid)
        next_grid = [[0.0 for _ in range(W)] for _ in range(H)]
        for r in range(H):
            for c in range(W):
                up = prev_grid[(r - 1) % H][c]
                down = prev_grid[(r + 1) % H][c]
                left = prev_grid[r][(c - 1) % W]
                right = prev_grid[r][(c + 1) % W]
                center = prev_grid[r][c]
                lap = up + down + left + right - 4.0 * center
                rhs = 0.2 * lap - 0.1 * math.tanh(center) + 0.05 * math.sin(center)
                next_grid[r][c] = center + float(dt) * rhs
        cur_grid = next_grid

    final_grid = np.array(cur_grid, dtype=np.float64)
    energy = np.array(energy_list, dtype=np.float64)
    return final_grid, energy
