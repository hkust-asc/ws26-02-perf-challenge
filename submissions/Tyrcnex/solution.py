"""
Optimized C++/CUDA (sm_70 V100) + CPython/NumPy C-API wrapper for Operation LegacyFlow.
"""

import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = os.path.join(_HERE, "_legacyflow.so")

_spec = importlib.util.spec_from_file_location("_legacyflow", _LIB_PATH)
_ext = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ext)

_solve = _ext.solve
_alloc_aligned_grid = _ext._alloc_aligned_grid
_POOL_SLOTS = _ext._POOL_SLOTS
_POOL_MAX_SLOTS = _ext._POOL_MAX_SLOTS
_POOL_MAX_ELEMS = _ext._POOL_MAX_ELEMS


def solve(P, M, grid, coords, steps, dt):
    return _solve(P, M, grid, coords, steps, dt)
