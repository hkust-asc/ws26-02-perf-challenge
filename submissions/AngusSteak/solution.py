"""ctypes front end for kernel.cu (compiled by build.sh)."""

import ctypes
import threading
import weakref
from pathlib import Path

import numpy as np

_lib = ctypes.CDLL(str(Path(__file__).resolve().parent / "libkernel.so"))
_ptr, _int = ctypes.c_void_p, ctypes.c_int
_lib.lf_error.restype = ctypes.c_char_p
_lib.lf_host_alloc.restype = _ptr
_lib.lf_host_alloc.argtypes = [ctypes.c_size_t]
_lib.lf_host_free.argtypes = [_ptr]
_lib.lf_solve.argtypes = [_ptr] * 4 + [_int] * 5 + [ctypes.c_double] + [_ptr] * 2


def _fail():
    raise RuntimeError(_lib.lf_error().decode())


class _PinnedPool:
    """Page-locked output memory, so the GPU writes straight into the returned arrays.

    A buffer is reused only once every array viewing it has been garbage collected.
    """

    MAX_IDLE = 2 << 30

    def __init__(self):
        self._lock = threading.RLock()  # finalizers may run inside a locked section
        self._idle = {}
        self._idle_bytes = 0

    def _alloc(self, size):
        return _lib.lf_host_alloc(size) or _fail()

    def _release(self, address, size):
        with self._lock:
            if self._idle_bytes + size <= self.MAX_IDLE:
                self._idle.setdefault(size, []).append(address)
                self._idle_bytes += size
                return
        _lib.lf_host_free(address)

    def array(self, shape):
        size = max(8 * int(np.prod(shape)), 8)
        with self._lock:
            idle = self._idle.get(size)
            address = idle.pop() if idle else None
            if address is not None:
                self._idle_bytes -= size
        if address is None:
            address = self._alloc(size)
            # Callers often hold the previous result during the next call: keep a spare.
            if size <= self.MAX_IDLE // 4:
                self._release(self._alloc(size), size)
        owner = (ctypes.c_char * size).from_address(address)
        weakref.finalize(owner, self._release, address, size).atexit = False
        return np.frombuffer(owner, dtype=np.float64, count=int(np.prod(shape))).reshape(shape)


_pool = _PinnedPool()
if _lib.lf_init():
    _fail()


def solve(P, M, grid, coords, steps, dt):
    P, M, grid = (np.ascontiguousarray(a, dtype=np.float64) for a in (P, M, grid))
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    n, d = P.shape
    h, w = grid.shape
    final_grid, energy = _pool.array((h, w)), _pool.array((n,))
    if _lib.lf_solve(
        P.ctypes.data, M.ctypes.data, grid.ctypes.data, coords.ctypes.data,
        n, d, h, w, int(steps), float(dt), final_grid.ctypes.data, energy.ctypes.data,
    ):
        _fail()
    return final_grid, energy
