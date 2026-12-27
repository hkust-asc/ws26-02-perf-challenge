import ctypes, os
import numpy as np

_LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "liblegacyflow.so"))
_LIB.run_grid_pde.argtypes = [
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double,
]
_LIB.run_grid_pde.restype = ctypes.c_int

def solve(P, M, grid, coords, steps, dt):
    P = np.ascontiguousarray(P, dtype=np.float64)
    M = np.ascontiguousarray(M, dtype=np.float64)
    grid = np.ascontiguousarray(grid, dtype=np.float64)
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    N, D = P.shape
    H, W = grid.shape

    S = (P @ M) @ P.T * (1.0 / np.sqrt(float(D)))
    S -= np.max(S, axis=1, keepdims=True)
    np.exp(S, out=S)
    S /= np.sum(S, axis=1, keepdims=True)
    U = S @ P
    energy = np.ascontiguousarray(np.sum(U * U, axis=1), dtype=np.float64)

    final_grid = np.empty((H, W), dtype=np.float64)
    dummy_c = np.empty((1, 2), dtype=np.int64)
    dummy_e = np.empty((1,), dtype=np.float64)
    rc = _LIB.run_grid_pde(
        grid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        (coords if N > 0 else dummy_c).ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        (energy if N > 0 else dummy_e).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        final_grid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        N, H, W, int(steps), float(dt),
    )
    if rc != 0:
        raise RuntimeError(f"CUDA error {rc}")
    return final_grid, energy
