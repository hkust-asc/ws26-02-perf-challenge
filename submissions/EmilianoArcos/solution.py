"""FP64 blocked attention and periodic diffusion."""
import math
import numpy as np

try:
    import torch
except ImportError:
    torch = None


def solve(P, M, grid, coords, steps, dt):
    gpu = torch is not None and torch.cuda.is_available()
    xp = torch if gpu else np
    n, d = P.shape
    if gpu:
        P, M, coords = (torch.as_tensor(x, device="cuda") for x in (P, M, coords))
        field = torch.as_tensor(grid, device="cuda")
        energy = P.new_empty(n)
    else:
        field = grid.copy()
        energy = np.empty(n, dtype=np.float64)

    # Split queries only. Every softmax row still sees all particles.
    rows = max(1, (256 << 20) // (8 * max(n, 1)))
    queries = P @ M
    for start in range(0, n, rows):
        block = slice(start, start + rows)
        scores = queries[block] @ P.T
        scores /= math.sqrt(d)
        if gpu:
            weights = torch.softmax(scores, dim=1)
        else:
            scores -= scores.max(axis=1, keepdims=True)
            weights = np.exp(scores, out=scores)
            weights /= weights.sum(axis=1, keepdims=True)
        u = weights @ P
        energy[block] = (u * u).sum(1)
        del scores, weights

    # Preserve every contribution, including coincident particles.
    indices = (coords[:, 0], coords[:, 1])
    if gpu:
        field.index_put_(indices, energy, accumulate=True)
    else:
        np.add.at(field, indices, energy)

    for _ in range(steps):
        lap = xp.roll(field, 1, 0) + xp.roll(field, -1, 0)
        lap += xp.roll(field, 1, 1)
        lap += xp.roll(field, -1, 1)
        lap -= 4.0 * field
        rhs = 0.2 * lap - 0.1 * xp.tanh(field) + 0.05 * xp.sin(field)
        field += dt * rhs

    if gpu:
        return field.cpu().numpy(), energy.cpu().numpy()
    return field, energy
