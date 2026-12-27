import torch


@torch.inference_mode()
def solve(P, M, grid, coords, steps, dt):
    P = torch.as_tensor(P, dtype=torch.float64, device="cuda")
    M = torch.as_tensor(M, dtype=torch.float64, device="cuda")
    g = torch.as_tensor(grid, dtype=torch.float64, device="cuda")
    coords = torch.as_tensor(coords, dtype=torch.long, device="cuda")

    D = P.shape[1]
    S = (P @ M) @ P.T
    S /= D ** 0.5
    A = torch.softmax(S, dim=1)
    U = A @ P
    energy = torch.sum(U * U, dim=1)

    g.index_put_((coords[:, 0], coords[:, 1]), energy, accumulate=True)

    for _ in range(steps):
        up = torch.roll(g, 1, dims=0)
        down = torch.roll(g, -1, dims=0)
        left = torch.roll(g, 1, dims=1)
        right = torch.roll(g, -1, dims=1)
        lap = up + down + left + right - 4.0 * g
        rhs = 0.2 * lap - 0.1 * torch.tanh(g) + 0.05 * torch.sin(g)
        g = g + dt * rhs

    return g.cpu().numpy(), energy.cpu().numpy()
