import ctypes
import os
import numpy as np

_lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "libkernel.so"))
_f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
_lib.solve_cuda.argtypes = [
    _f64, _f64, _f64, _i64,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_double,
    _f64, _f64,
]
_lib.solve_cuda.restype = None

def solve(P, M, grid, coords, steps, dt):
    P = np.ascontiguousarray(P, dtype=np.float64)
    M = np.ascontiguousarray(M, dtype=np.float64)
    G = np.ascontiguousarray(grid, dtype=np.float64)
    C = np.ascontiguousarray(coords, dtype=np.int64)
    N, D = P.shape
    H, W = G.shape
    out_G = np.empty((H, W), dtype=np.float64)
    out_E = np.empty((N,), dtype=np.float64)
    _lib.solve_cuda(P, M, G, C, N, D, H, W, int(steps), float(dt), out_G, out_E)
    return out_G, out_E
