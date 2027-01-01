import torch
import math


@torch.no_grad()
def solve(P, M, grid, coords, steps, dt):

    P = torch.as_tensor(P, device="cuda")
    M = torch.as_tensor(M, device="cuda")
    g = torch.as_tensor(grid, device="cuda").contiguous()
    coords = torch.as_tensor(coords, device="cuda")

    N, D = P.shape
    H, W = g.shape

    # Phase 1: Attention
    Q = P @ M
    energy = torch.empty(N, device="cuda", dtype=torch.float64)

    for i in range(0, N, 2048):
        S = (Q[i:i+2048] @ P.T) / math.sqrt(D)
        A = torch.softmax(S, dim=1)
        U = A @ P
        energy[i:i+2048] = U.square().sum(dim=1)

    # Phase 2: Scatter-add
    idx = coords[:, 0] * W + coords[:, 1]
    g.view(-1).index_add_(0, idx, energy)

    # Phase 3: Diffusion
    for _ in range(steps):
        lap = (
            g.roll(1, 0) + g.roll(-1, 0)
            + g.roll(1, 1) + g.roll(-1, 1)
            - 4.0 * g
        )

        g = g + dt * (
            0.2 * lap
            - 0.1 * torch.tanh(g)
            + 0.05 * torch.sin(g)
        )

    return g.cpu().numpy(), energy.cpu().numpy()