"""
Optimized C++/CUDA (sm_70 V100) + OpenMP AVX2 implementation for Operation LegacyFlow.
"""

import ctypes
import os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = os.path.join(_HERE, "_legacyflow.so")
_lib = ctypes.CDLL(_LIB_PATH)

_lib.lf_init.argtypes = []
_lib.lf_init.restype = ctypes.c_int

_lib.lf_solve.argtypes = [
    ctypes.c_void_p,  # P
    ctypes.c_void_p,  # M
    ctypes.c_void_p,  # grid
    ctypes.c_void_p,  # coords
    ctypes.c_int,     # N
    ctypes.c_int,     # D
    ctypes.c_int,     # H
    ctypes.c_int,     # W
    ctypes.c_int,     # steps
    ctypes.c_double,  # dt
    ctypes.c_void_p,  # out_grid
    ctypes.c_void_p,  # out_energy
]
_lib.lf_solve.restype = ctypes.c_int

_rc = _lib.lf_init()
if _rc != 0:
    raise RuntimeError(f"lf_init failed with code {_rc}")


def solve(P, M, grid, coords, steps, dt):
    P_c = np.ascontiguousarray(P, dtype=np.float64)
    M_c = np.ascontiguousarray(M, dtype=np.float64)
    grid_c = np.ascontiguousarray(grid, dtype=np.float64)
    coords_c = np.ascontiguousarray(coords, dtype=np.int64)

    N, D = P_c.shape
    H, W = grid_c.shape

    out_grid = np.empty((H, W), dtype=np.float64)
    out_energy = np.empty((N,), dtype=np.float64)

    rc = _lib.lf_solve(
        P_c.ctypes.data,
        M_c.ctypes.data,
        grid_c.ctypes.data,
        coords_c.ctypes.data,
        int(N),
        int(D),
        int(H),
        int(W),
        int(steps),
        float(dt),
        out_grid.ctypes.data,
        out_energy.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f"lf_solve failed with code {rc}")
    return out_grid, out_energy
