import math
import numpy as np
import torch

_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def solve(P, M, grid, coords, steps, dt):
    Pt = torch.from_numpy(np.ascontiguousarray(P, dtype=np.float64)).to(_DEV)
    Mt = torch.from_numpy(np.ascontiguousarray(M, dtype=np.float64)).to(_DEV)
    gt = torch.from_numpy(np.ascontiguousarray(grid, dtype=np.float64)).to(_DEV).clone()
    ct = torch.from_numpy(np.ascontiguousarray(coords, dtype=np.int64)).to(_DEV)
    N, D = Pt.shape
    H, W = gt.shape
    if N > 0:
        s = torch.mm(torch.mm(Pt, Mt), Pt.t()) * (1.0 / math.sqrt(float(D)))
        a = torch.softmax(s, dim=1)
        u = torch.mm(a, Pt)
        e = (u * u).sum(dim=1)
        idx = ct[:, 0] * W + ct[:, 1]
        gt.view(-1).index_add_(0, idx, e)
    else:
        e = torch.empty((0,), dtype=torch.float64, device=_DEV)
    dt = float(dt)
    for _ in range(int(steps)):
        lap = (torch.roll(gt, 1, 0) + torch.roll(gt, -1, 0)
               + torch.roll(gt, 1, 1) + torch.roll(gt, -1, 1) - 4.0 * gt)
        gt = gt + dt * (0.2 * lap - 0.1 * torch.tanh(gt) + 0.05 * torch.sin(gt))
    return gt.cpu().numpy(), e.cpu().numpy()
