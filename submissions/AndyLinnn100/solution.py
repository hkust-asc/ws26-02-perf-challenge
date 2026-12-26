"""
CUDA FP64 baseline solver for Operation LegacyFlow.
Loads libkernel.so (compiled via build.sh) and invokes solve_cuda via ctypes.
"""

import ctypes
from pathlib import Path

import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "libkernel.so"
if not _LIB_PATH.exists():
    raise RuntimeError(
        f"Compiled CUDA library not found at {_LIB_PATH}. Run `bash build.sh` first."
    )

_lib = ctypes.CDLL(str(_LIB_PATH))

_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_int64_p = ctypes.POINTER(ctypes.c_int64)

_lib.solve_cuda.argtypes = [
    _c_double_p,  # P
    _c_double_p,  # M
    _c_double_p,  # grid
    _c_int64_p,   # coords
    ctypes.c_int,  # N
    ctypes.c_int,  # D
    ctypes.c_int,  # H
    ctypes.c_int,  # W
    ctypes.c_int,  # steps
    ctypes.c_double,  # dt
    _c_double_p,  # out_grid
    _c_double_p,  # out_energy
]
_lib.solve_cuda.restype = ctypes.c_int


def solve(P, M, grid, coords, steps, dt):
    P_c = np.ascontiguousarray(P, dtype=np.float64)
    M_c = np.ascontiguousarray(M, dtype=np.float64)
    grid_c = np.ascontiguousarray(grid, dtype=np.float64)
    coords_c = np.ascontiguousarray(coords, dtype=np.int64)

    N, D = P_c.shape
    H, W = grid_c.shape

    out_grid = np.empty((H, W), dtype=np.float64)
    out_energy = np.empty((N,), dtype=np.float64)

    rc = _lib.solve_cuda(
        P_c.ctypes.data_as(_c_double_p),
        M_c.ctypes.data_as(_c_double_p),
        grid_c.ctypes.data_as(_c_double_p),
        coords_c.ctypes.data_as(_c_int64_p),
        int(N),
        int(D),
        int(H),
        int(W),
        int(steps),
        float(dt),
        out_grid.ctypes.data_as(_c_double_p),
        out_energy.ctypes.data_as(_c_double_p),
    )
    if rc != 0:
        raise RuntimeError(f"solve_cuda failed with exit code {rc}")

    return out_grid, out_energy
