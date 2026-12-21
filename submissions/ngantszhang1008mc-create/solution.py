"""LegacyFlow entry point. Run build.sh once before importing this module."""

import ctypes as ct
from pathlib import Path

import numpy as np

_lib = ct.CDLL(str(Path(__file__).with_name("libflow.so")))
_double = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
_coords = np.ctypeslib.ndpointer(np.int64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
_lib.flow.argtypes = [
    _double, _double, _double, _coords, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
    ct.c_int, ct.c_double, _double, _double,
]
_lib.flow.restype = ct.c_char_p


def solve(P, M, grid, coords, steps, dt):
    n, d = P.shape
    h, w = grid.shape
    if M.shape != (d, d) or coords.shape != (n, 2) or min(n, d, h, w) < 1:
        raise ValueError("Inconsistent LegacyFlow input shapes")
    final_grid = np.empty((h, w), dtype=np.float64)
    energy = np.empty(n, dtype=np.float64)
    error = _lib.flow(
        np.ascontiguousarray(P), np.ascontiguousarray(M),
        np.ascontiguousarray(grid), np.ascontiguousarray(coords),
        n, d, h, w, steps, dt, final_grid, energy,
    )
    if error:
        raise RuntimeError(error.decode())
    return final_grid, energy
