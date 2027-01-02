"""NumPy-compatible entry points. All result storage is owned by the caller."""
import ctypes as ct
from pathlib import Path

import numpy as np
import torch

_native = ct.CDLL(str(Path(__file__).resolve().with_name("liblf.so")))
_run = _native.lf_solve
_run.argtypes = ([ct.c_void_p] * 4 + [ct.c_int] * 5 + [ct.c_double]
                 + [ct.c_void_p] * 2 + [ct.c_int])
_run.restype = ct.c_int


def _call(P, M, grid, coords, steps, dt, fast):
    p = np.ascontiguousarray(P, dtype=np.float64)
    m = np.ascontiguousarray(M, dtype=np.float64)
    src = np.ascontiguousarray(grid, dtype=np.float64)
    xy = np.ascontiguousarray(coords, dtype=np.int64)
    n, d = p.shape
    h, w = src.shape
    if m.shape != (d, d) or xy.shape != (n, 2):
        raise ValueError("M or coordinates do not match P")
    if not (0 <= steps < 2**31 and 0 < n*d < 2**31 and 0 < h*w < 2**31):
        raise ValueError("unsupported dimensions or step count")
    # A fresh page-locked owner for every call. Slices keep it alive after
    # return. Reusing the allocator does not reuse a prior output's value.
    out = torch.empty(h*w+n, device="cpu", dtype=torch.float64, pin_memory=True).numpy()
    field, energy = out[:h*w].reshape(h, w), out[h*w:]
    rc = _run(p.ctypes.data, m.ctypes.data, src.ctypes.data, xy.ctypes.data,
              n, d, h, w, int(steps), float(dt), field.ctypes.data,
              energy.ctypes.data, int(fast))
    if rc:
        origin = "cuBLAS" if rc >= 10000 else "CUDA"
        raise RuntimeError(f"{origin} failed, status {rc % 10000}")
    return field, energy


def solve(P, M, grid, coords, steps, dt):
    return _call(P, M, grid, coords, steps, dt, True)


def solve_fp64(P, M, grid, coords, steps, dt):
    """Control for diagnostics, using FP64 wire, GEMMs and libdevice."""
    return _call(P, M, grid, coords, steps, dt, False)


def solve_double_grid(P, M, grid, coords, steps, dt):
    """Use the mixed attention path but retain FP64 stencil arithmetic."""
    return _call(P, M, grid, coords, steps, dt, 2)
