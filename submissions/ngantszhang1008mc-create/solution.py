"""LegacyFlow entry point. Run build.sh once before importing this module."""
import ctypes as ct
from pathlib import Path
from weakref import finalize

import numpy as np

_lib = ct.CDLL(str(Path(__file__).with_name("libflow.so")))
_double = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
_coords = np.ctypeslib.ndpointer(np.int64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
_lib.flow.argtypes = [
    _double, _double, _double, _coords, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
    ct.c_int, ct.c_double, _double, _double,
]
_lib.flow.restype = ct.c_char_p
_pinned = hasattr(_lib, "allocate_host")
if _pinned:
    _lib.allocate_host.argtypes = [ct.c_size_t]
    _lib.allocate_host.restype = ct.c_void_p
    _lib.free_host.argtypes = [ct.c_void_p]
    _lib.free_host.restype = None
_spares = []
_limit = 192 << 20


def _recycle(size, address):
    _spares.append((size, address))
    while len(_spares) > 6 or sum(s for s, _ in _spares) > _limit:
        _lib.free_host(_spares.pop(0)[1])


def _grid(h, w):
    size = 8 * h * w
    if not _pinned or not (65536 <= size <= _limit):
        return np.empty((h, w), dtype=np.float64)
    available = min(((s, i) for i, (s, _) in enumerate(_spares) if s >= size), default=None)
    if available is None:
        capacity = (size + 65535) & -65536
        ptr = _lib.allocate_host(capacity)
        if not ptr:
            return np.empty((h, w), dtype=np.float64)
        extra = _lib.allocate_host(capacity) if capacity <= _limit // 3 else None
        if extra:
            _recycle(capacity, extra)
    else:
        capacity, ptr = _spares.pop(available[1])
    # The buffer, not the ndarray, owns the allocation. A slice, memoryview
    # or array created via .base must keep it out of the pool too.
    buf = (ct.c_double * (h * w)).from_address(ptr)
    release = finalize(buf, _recycle, capacity, ptr)
    release.atexit = False
    return np.ndarray((h, w), dtype=np.float64, buffer=buf)


def solve(P, M, grid, coords, steps, dt) -> tuple[np.ndarray, np.ndarray]:
    """Return a new periodic field and the energy of each particle in input order."""
    n, d = P.shape
    h, w = grid.shape
    if M.shape != (d, d) or coords.shape != (n, 2) or min(n, d, h, w) < 1:
        raise ValueError("Inconsistent LegacyFlow input shapes")
    final_grid = _grid(h, w)
    energy = np.empty(n, dtype=np.float64)
    error = _lib.flow(
        np.ascontiguousarray(P), np.ascontiguousarray(M),
        np.ascontiguousarray(grid), np.ascontiguousarray(coords),
        n, d, h, w, steps, dt, final_grid, energy,
    )
    if error:
        raise RuntimeError(error.decode())
    return final_grid, energy
