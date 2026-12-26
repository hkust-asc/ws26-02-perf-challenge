"""LegacyFlow solver: a thin ctypes wrapper around the CUDA code in kernel.cu."""

import ctypes
from pathlib import Path

import numpy as np

_lib = ctypes.CDLL(str(Path(__file__).resolve().parent / "libkernel.so"))
_ptr, _int = ctypes.c_void_p, ctypes.c_int
_lib.lf_error.restype = ctypes.c_char_p
_lib.lf_init.restype = _int
_lib.lf_solve.restype = _int
_lib.lf_solve.argtypes = [_ptr] * 4 + [_int] * 5 + [ctypes.c_double, _ptr, _ptr]


def _check(status):
    if status:
        raise RuntimeError(_lib.lf_error().decode())


_check(_lib.lf_init())


def solve(P, M, grid, coords, steps, dt):
    P = np.ascontiguousarray(P, dtype=np.float64)
    M = np.ascontiguousarray(M, dtype=np.float64)
    grid = np.ascontiguousarray(grid, dtype=np.float64)
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    N, D = P.shape
    H, W = grid.shape
    final_grid = np.empty((H, W), dtype=np.float64)
    energy = np.empty(N, dtype=np.float64)
    _check(
        _lib.lf_solve(
            P.ctypes.data, M.ctypes.data, grid.ctypes.data, coords.ctypes.data,
            N, D, H, W, int(steps), float(dt), final_grid.ctypes.data, energy.ctypes.data,
        )
    )
    return final_grid, energy
