"""LegacyFlow entry point: passes the arrays to the CUDA solver and returns its results."""

import ctypes
import weakref
from pathlib import Path

import numpy as np

_lib = ctypes.CDLL(str(Path(__file__).resolve().parent / "liblegacyflow.so"))
_f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_i64 = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
_lib.legacyflow_solve.argtypes = [
    _f64, _f64, _f64, _i64,  # P, M, grid, coords
    *[ctypes.c_int] * 5,  # N, D, H, W, steps
    ctypes.c_double,  # dt
    _f64, _f64, ctypes.c_int,  # final_grid, energy, grid_is_pinned
]
_lib.legacyflow_solve.restype = ctypes.c_int
_lib.legacyflow_allocate_pinned.argtypes = [ctypes.c_size_t]
_lib.legacyflow_allocate_pinned.restype = ctypes.c_void_p
_lib.legacyflow_free_pinned.argtypes = [ctypes.c_void_p]
_lib.legacyflow_free_pinned.restype = None


class PinnedGridPool:
    """Page-locked result arrays that the GPU can write to directly.

    Allocating page-locked memory is slow, so a buffer is used again once no array refers to it any
    more. Only the memory is reused: every call overwrites the whole buffer.
    """

    MIN_CELLS = 1 << 17  # smaller grids use ordinary memory
    MAX_CELLS = 1 << 27  # limit for all buffers together (1 GiB)

    def __init__(self):
        self._free = {}  # cells -> addresses of unused buffers
        self._allocated = {}  # cells -> number of existing buffers

    def new_grid(self, H, W):
        """Return an uninitialized (H, W) array and whether it is page-locked."""
        cells = H * W
        if cells < self.MIN_CELLS:
            return np.empty((H, W)), False
        free = self._free.setdefault(cells, [])
        if not free:
            self._release_other_sizes(cells)
            for _ in range(2):  # the caller usually still holds the previous result
                self._allocate(cells)
        if not free:
            return np.empty((H, W)), False
        address = free.pop()
        buffer = (ctypes.c_double * cells).from_address(address)
        weakref.finalize(buffer, free.append, address)  # runs when the last view is gone
        return np.frombuffer(buffer).reshape(H, W), True

    def _total_cells(self):
        return sum(cells * count for cells, count in self._allocated.items())

    def _allocate(self, cells):
        if self._total_cells() + cells > self.MAX_CELLS:
            return
        address = _lib.legacyflow_allocate_pinned(8 * cells)
        if address:
            self._free[cells].append(address)
            self._allocated[cells] = self._allocated.get(cells, 0) + 1

    def _release_other_sizes(self, cells):
        for size, free in self._free.items():
            while size != cells and free and self._total_cells() + 2 * cells > self.MAX_CELLS:
                _lib.legacyflow_free_pinned(free.pop())
                self._allocated[size] -= 1


_pool = PinnedGridPool()


def solve(P, M, grid, coords, steps, dt):
    P, M, grid = (np.ascontiguousarray(x, dtype=np.float64) for x in (P, M, grid))
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    (N, D), (H, W) = P.shape, grid.shape
    final_grid, is_pinned = _pool.new_grid(H, W)
    energy = np.empty(N)
    status = _lib.legacyflow_solve(
        P, M, grid, coords, N, D, H, W, int(steps), float(dt), final_grid, energy, is_pinned
    )
    if status:
        raise RuntimeError(f"legacyflow_solve failed with error {status}, see stderr")
    return final_grid, energy
