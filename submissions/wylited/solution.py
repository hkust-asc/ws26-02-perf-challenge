"""
Optimized C++/CUDA (sm_70 V100) + OpenMP AVX2 implementation for Operation LegacyFlow (v13).
"""

import atexit
import ctypes
import os
import threading
from collections import deque
from weakref import finalize
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = os.path.join(_HERE, "_legacyflow.so")
_lib = ctypes.CDLL(_LIB_PATH)

_lib.lf_init.argtypes = []
_lib.lf_init.restype = ctypes.c_int

_lib.lf_shutdown.argtypes = []
_lib.lf_shutdown.restype = None

_lib.lf_alloc_pinned_output.argtypes = [ctypes.c_size_t]
_lib.lf_alloc_pinned_output.restype = ctypes.c_void_p

_lib.lf_free_pinned_output.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_lib.lf_free_pinned_output.restype = None

_lib.lf_solve_ex.argtypes = [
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
    ctypes.c_int,     # out_pinned
]
_lib.lf_solve_ex.restype = ctypes.c_int

_rc = _lib.lf_init()
if _rc != 0:
    raise RuntimeError(f"lf_init failed with code {_rc}")

atexit.register(_lib.lf_shutdown)

_POOL_LOCK = threading.Lock()
_SOLVE_LOCK = threading.Lock()
_FREE_BUFFERS = deque(maxlen=4)
_CTYPE_CACHE = {}
_MIN_PINNED_BYTES = 1 << 20    # 1 MiB
_MAX_PINNED_BYTES = 256 << 20  # 256 MiB
_DISABLE_PINNED = os.getenv("LF_NO_PINNED_OUT") == "1"


def _recycle_raw(buf):
    with _POOL_LOCK:
        _FREE_BUFFERS.append(buf)


def _alloc_out_grid(shape, n_grid):
    nbytes = n_grid * 8
    if _DISABLE_PINNED or nbytes < _MIN_PINNED_BYTES or nbytes > _MAX_PINNED_BYTES:
        return np.empty(shape, dtype=np.float64), 0

    raw = None
    with _POOL_LOCK:
        for _ in range(len(_FREE_BUFFERS)):
            cand = _FREE_BUFFERS.popleft()
            if nbytes <= len(cand) < 2 * nbytes:
                raw = cand
                break
            _FREE_BUFFERS.append(cand)
        if raw is None:
            ptr = _lib.lf_alloc_pinned_output(nbytes)
            if not ptr and _FREE_BUFFERS:
                _FREE_BUFFERS.clear()
                ptr = _lib.lf_alloc_pinned_output(nbytes)
            if not ptr:
                return np.empty(shape, dtype=np.float64), 0
            raw = (ctypes.c_ubyte * nbytes).from_address(ptr)
            finalize(raw, _lib.lf_free_pinned_output, ptr, nbytes)

    ctype = _CTYPE_CACHE.get(n_grid)
    if ctype is None:
        ctype = ctypes.c_double * n_grid
        _CTYPE_CACHE[n_grid] = ctype
    owner = ctype.from_buffer(raw)
    finalize(owner, _recycle_raw, raw)
    return np.ndarray(shape, dtype=np.float64, buffer=owner), 1


def solve(P, M, grid, coords, steps, dt):
    P_c = P if (isinstance(P, np.ndarray) and P.dtype == np.float64 and P.flags.c_contiguous) else np.ascontiguousarray(P, dtype=np.float64)
    M_c = M if (isinstance(M, np.ndarray) and M.dtype == np.float64 and M.flags.c_contiguous) else np.ascontiguousarray(M, dtype=np.float64)
    grid_c = grid if (isinstance(grid, np.ndarray) and grid.dtype == np.float64 and grid.flags.c_contiguous) else np.ascontiguousarray(grid, dtype=np.float64)
    coords_c = coords if (isinstance(coords, np.ndarray) and coords.dtype == np.int64 and coords.flags.c_contiguous) else np.ascontiguousarray(coords, dtype=np.int64)

    N, D = P_c.shape
    H, W = grid_c.shape
    if D == 0 or H == 0 or W == 0 or M_c.shape != (D, D) or coords_c.shape != (N, 2):
        raise ValueError("Incompatible particle, metric, grid or coordinate dimensions")

    n_grid = H * W
    out_grid, out_pinned = _alloc_out_grid((H, W), n_grid)
    out_energy = np.empty((N,), dtype=np.float64)

    with _SOLVE_LOCK:
        rc = _lib.lf_solve_ex(
            P_c.__array_interface__["data"][0],
            M_c.__array_interface__["data"][0],
            grid_c.__array_interface__["data"][0],
            coords_c.__array_interface__["data"][0],
            int(N),
            int(D),
            int(H),
            int(W),
            int(steps),
            float(dt),
            out_grid.__array_interface__["data"][0],
            out_energy.__array_interface__["data"][0],
            int(out_pinned),
        )
    if rc != 0:
        raise RuntimeError(f"lf_solve_ex failed with code {rc}")
    return out_grid, out_energy
