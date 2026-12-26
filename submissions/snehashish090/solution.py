"""
Optimized C++/CUDA (sm_70 V100) + OpenMP AVX2 implementation for Operation LegacyFlow.
"""

import ctypes
import os
import sys
import threading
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


_POOL_LOCK = threading.Lock()
_SOLVE_LOCK = threading.Lock()
_POOL_SLOTS = []
_POOL_MAX_SLOTS = 4
_POOL_MAX_ELEMS = 16_777_216  # 128 MiB per slot max (<= 512 MiB total)
<<<<<<< HEAD
=======
_POOL_PREALLOC_SLOTS = 3
_POOL_PREALLOC_ELEMS = 4_194_304  # 32 MiB/slot (96 MiB total, covers up to 2048x2048)

for _i in range(_POOL_PREALLOC_SLOTS):
    _slot = np.empty(_POOL_PREALLOC_ELEMS + 8, dtype=np.float64)
    _slot[::512] = 0.0
    _POOL_SLOTS.append(_slot)
del _i, _slot
>>>>>>> 6d8ec9a (v13)


def _alloc_aligned_grid(n_grid, H, W):
    need = n_grid + 8
    if n_grid <= _POOL_MAX_ELEMS:
        with _POOL_LOCK:
            free_idx = -1
            free_sz = -1
            for i in range(len(_POOL_SLOTS)):
                # Refcount 2 = only _POOL_SLOTS[i] plus the getrefcount arg.
                if sys.getrefcount(_POOL_SLOTS[i]) == 2:
                    sz = _POOL_SLOTS[i].size
                    if sz >= need:
                        raw_grid = _POOL_SLOTS[i]
                        pad = ((64 - (raw_grid.ctypes.data & 63)) & 63) // 8
                        return raw_grid, raw_grid[pad:pad + n_grid].reshape(H, W)
                    if free_idx < 0 or sz < free_sz:
                        free_idx = i
                        free_sz = sz
            raw_grid = np.empty(need, dtype=np.float64)
            if len(_POOL_SLOTS) < _POOL_MAX_SLOTS:
                # Pre-fault pages once so subsequent NT-store decodes avoid page faults.
                raw_grid[::512] = 0.0
                _POOL_SLOTS.append(raw_grid)
            elif free_idx >= 0:
                raw_grid[::512] = 0.0
                _POOL_SLOTS[free_idx] = raw_grid
            pad = ((64 - (raw_grid.ctypes.data & 63)) & 63) // 8
            return raw_grid, raw_grid[pad:pad + n_grid].reshape(H, W)
    raw_grid = np.empty(need, dtype=np.float64)
    pad = ((64 - (raw_grid.ctypes.data & 63)) & 63) // 8
    return raw_grid, raw_grid[pad:pad + n_grid].reshape(H, W)


def solve(P, M, grid, coords, steps, dt):
    P_c = np.ascontiguousarray(P, dtype=np.float64)
    M_c = np.ascontiguousarray(M, dtype=np.float64)
    grid_c = np.ascontiguousarray(grid, dtype=np.float64)
    coords_c = np.ascontiguousarray(coords, dtype=np.int64)

    N, D = P_c.shape
    H, W = grid_c.shape

    n_grid = H * W
    raw_grid, out_grid = _alloc_aligned_grid(n_grid, H, W)
    out_energy = np.empty((N,), dtype=np.float64)

    with _SOLVE_LOCK:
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
