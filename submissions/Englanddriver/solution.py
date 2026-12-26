import torch
import math

@torch.inference_mode()
def solve(P, M, grid, coords, steps, dt):

    # Transfer data to GPU
    P = torch.as_tensor(P, device="cuda")
    M = torch.as_tensor(M, device="cuda")
    g = torch.as_tensor(grid, device="cuda")
    coords = torch.as_tensor(coords, device="cuda")

    # Phase 1: Particle energy
    scores = (P @ M) @ P.T
    scores.mul_(1.0 / math.sqrt(P.shape[1]))

    A = torch.softmax(scores, dim=1)
    U = A @ P
    energy = (U * U).sum(dim=1)

    # Phase 2: Scatter-Add
    g.index_put_(
        (coords[:, 0], coords[:, 1]),
        energy,
        accumulate=True
    )

    # Phase 3: Reaction-Diffusion
    for _ in range(steps):
        lap = (
            torch.roll(g, 1, 0)
            + torch.roll(g, -1, 0)
            + torch.roll(g, 1, 1)
            + torch.roll(g, -1, 1)
            - 4.0 * g
        )

        g = g + dt * (
            0.2 * lap
            - 0.1 * torch.tanh(g)
            + 0.05 * torch.sin(g)
        )

    return g.cpu().numpy(), energy.cpu().numpy()

