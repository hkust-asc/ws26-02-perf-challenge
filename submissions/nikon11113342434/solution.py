"""LegacyFlow in float64, using the same operations on CUDA and CPU."""

import math

import numpy as np
import torch


# Limit temporary storage to two blocks of scores/weights, each at most 512 x N.
BLOCK_ROWS = 512


def _particle_energy(particles, metric):
    n, d = particles.shape
    queries = (particles @ metric) / math.sqrt(d)
    energy = particles.new_empty(n)

    for start in range(0, n, BLOCK_ROWS):
        rows = slice(start, start + BLOCK_ROWS)
        # Split only the queries: each softmax still sees all N particles.
        scores = queries[rows] @ particles.T
        average = torch.softmax(scores, dim=1) @ particles
        energy[rows] = average.square().sum(dim=1)

    return energy


@torch.inference_mode()
def solve(P, M, grid, coords, steps, dt):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    particles = torch.as_tensor(np.ascontiguousarray(P), device=device)
    metric = torch.as_tensor(np.ascontiguousarray(M), device=device)
    energy = _particle_energy(particles, metric)

    # Copy the input grid, even on CPU. Repeated cell indices must all add up.
    field = torch.tensor(np.ascontiguousarray(grid), device=device)
    rows, cols = torch.as_tensor(np.ascontiguousarray(coords), device=device).T
    cells = rows * field.shape[1] + cols
    field.view(-1).scatter_add_(0, cells, energy)

    for _ in range(steps):
        # roll wraps opposite edges. Keep field unchanged until all cells' rates
        # have been computed from this same time step.
        lap = field.roll(1, 0) + field.roll(-1, 0)
        lap.add_(field.roll(1, 1))
        lap.add_(field.roll(-1, 1))
        lap.add_(field, alpha=-4.0)

        rate = lap.mul_(0.2)
        rate.add_(field.tanh(), alpha=-0.1)
        rate.add_(field.sin(), alpha=0.05)
        field.add_(rate, alpha=dt)

    return field.cpu().numpy(), energy.cpu().numpy()
