"""
Optimized C++/CUDA (sm_70 V100) + CPython/NumPy C-API wrapper for Operation LegacyFlow (v13).
"""

import atexit
import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = os.path.join(_HERE, "_legacyflow.so")

_spec = importlib.util.spec_from_file_location("_legacyflow", _LIB_PATH)
_ext = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ext)

atexit.register(_ext.shutdown)
_solve = _ext.solve


def solve(P, M, grid, coords, steps, dt):
    return _solve(P, M, grid, coords, steps, dt)
