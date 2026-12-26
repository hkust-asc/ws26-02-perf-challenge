import math

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64



def attention_energy(P, M):
  
    D = P.shape[1]
    Q=P@M
   
    S=(Q@P.T)*(1/D**0.5)
   
    A=torch.softmax(S,dim=1)
    
    U=A@P
    E=(U*U).sum(dim=1)
    return E


def deposit(grid, coords, energy):
    
    H, W = grid.shape
  
    flat= coords[:,0]*W+coords[:,1]
    
    out = grid.clone().reshape(-1)
    out.index_add_(0,flat,energy)
    return out.reshape(H,W)



def stencil_step(cur, dt):
    
    
    up=torch.roll(cur,1,dims=0)
    down=torch.roll(cur,-1,dims=0)
    left=torch.roll(cur,1,dims=1)
    right=torch.roll(cur,-1,dims=1)
   
    
    lap = up+down+left+right-4*cur
    rhs=0.2*lap-0.1*torch.tanh(cur)+0.05*torch.sin(cur)
    return cur+float(dt)*rhs
    



def solve(P, M, grid, coords, steps, dt):
    """Wire the labs together. Must return NumPy float64 arrays (final_grid, energy)."""
    with torch.no_grad():
        Pt = torch.tensor(P, dtype=DTYPE, device=DEVICE)
        Mt = torch.tensor(M, dtype=DTYPE, device=DEVICE)
        cur = torch.tensor(grid, dtype=DTYPE, device=DEVICE)
        ct = torch.tensor(coords, dtype=torch.int64, device=DEVICE)

        energy = attention_energy(Pt, Mt)
        cur = deposit(cur, ct, energy)
        for _ in range(int(steps)): 
            cur = stencil_step(cur, dt)
        return cur.cpu().numpy().astype(np.float64), energy.cpu().numpy().astype(np.float64) 
