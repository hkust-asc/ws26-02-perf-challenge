import ctypes
import os
import weakref
from pathlib import Path

import numpy as np

_lib = ctypes.CDLL(str(Path(__file__).resolve().parent / "liblegacyflow.so"))
_ptr, _int, _dbl = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
_lib.lf_solve.argtypes = [_ptr] * 4 + [_int] * 5 + [_dbl, _int, _ptr, _ptr]
_lib.lf_solve.restype = _int
_lib.lf_error.restype = ctypes.c_char_p
_lib.lf_alloc.argtypes, _lib.lf_alloc.restype = [ctypes.c_size_t], _ptr
_lib.lf_free.argtypes, _lib.lf_free.restype = [_ptr], None

_THREADS = min(4, len(os.sched_getaffinity(0)))
_KEEP = 256 << 20  # keep at most this many bytes of unused output buffers
_free = {}         # size -> list of unused pinned buffers


class _Buffer(np.ndarray):
    """Only exists so that weakref can tell us when a result is no longer used."""


def _give_back(size, address):
    if size + sum(s * len(v) for s, v in _free.items()) > _KEEP:
        _lib.lf_free(address)
    else:
        _free.setdefault(size, []).append(address)


def _output(shape):
    """A float64 array in pinned memory, so the GPU writes the result straight into it.
    The memory is reused only after the caller has dropped the array."""
    size = int(np.prod(shape)) * 8
    pool = _free.get(size)
    address = pool.pop() if pool else _lib.lf_alloc(size)
    if not address:
        raise MemoryError("could not allocate pinned memory")
    raw = (_dbl * (size // 8)).from_address(address)
    owner = np.frombuffer(raw, dtype=np.float64).view(_Buffer)
    weakref.finalize(owner, _give_back, size, address).atexit = False
    return np.asarray(memoryview(owner)).reshape(shape), address


def solve(P, M, grid, coords, steps, dt):
    P, M, grid = (np.ascontiguousarray(a, dtype=np.float64) for a in (P, M, grid))
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    (N, D), (H, W) = P.shape, grid.shape
    out_grid, grid_at = _output((H, W))
    out_energy, energy_at = _output((N,))
    if _lib.lf_solve(P.ctypes.data, M.ctypes.data, grid.ctypes.data, coords.ctypes.data,
                     N, D, H, W, int(steps), float(dt), _THREADS, grid_at, energy_at):
        raise RuntimeError(_lib.lf_error().decode())
    return out_grid, out_energy
