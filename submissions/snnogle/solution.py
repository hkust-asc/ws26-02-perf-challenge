import math
import torch

def solve(P, M, grid, coords, steps, dt):
    dev = "cuda"

    p = torch.as_tensor(P, dtype=torch.float64, device=dev)
    m = torch.as_tensor(M, dtype=torch.float64, device=dev)
    cur = torch.as_tensor(grid, dtype=torch.float64, device=dev).clone()
    idx = torch.as_tensor(coords, dtype=torch.int64, device=dev)

    n, d = p.shape

    q = p @ m
    scores = q @ p.transpose(0, 1)

    scores.mul_(1.0 / math.sqrt(d))
    scores.sub_(scores.amax(dim=1, keepdim=True))
    scores.exp_()
    scores.div_(scores.sum(dim=1, keepdim=True))

    u = scores @ p
    energy = (u * u).sum(dim=1)

    h, w = cur.shape
    flat_idx = idx[:, 0] * w + idx[:, 1]
    cur.view(-1).scatter_add_(0, flat_idx, energy)

    dt = float(dt)
    for _ in range(int(steps)):
        lap = (
            torch.roll(cur, 1, 0)
            + torch.roll(cur, -1, 0)
            + torch.roll(cur, 1, 1)
            + torch.roll(cur, -1, 1)
            - 4.0 * cur
        )
        cur = cur + dt * (
            0.2 * lap
            - 0.1 * torch.tanh(cur)
            + 0.05 * torch.sin(cur)
        )

    return cur.cpu().numpy(), energy.cpu().numpy()