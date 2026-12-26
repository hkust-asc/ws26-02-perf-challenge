import os
import ctypes
import numpy as np

lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libkernel.so")
lib = ctypes.CDLL(lib_path)

lib.run.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_longlong),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_int
]

lib.alloc_pinned.argtypes = [ctypes.c_size_t]
lib.alloc_pinned.restype = ctypes.c_void_p
lib.free_pinned.argtypes = [ctypes.c_void_p]

# 全局缓存：key=(shape, dtype) -> (ptr, numpy_view)
_pinned = {}

def _ctypes_type(dtype):
    if dtype == np.float64:
        return ctypes.c_double
    if dtype == np.int64:
        return ctypes.c_longlong
    raise TypeError(f"unsupported dtype {dtype}")

def get_pinned(shape, dtype):
    key = (tuple(shape), dtype)
    if key not in _pinned:
        size = int(np.prod(shape))
        nbytes = size * np.dtype(dtype).itemsize
        ptr = lib.alloc_pinned(nbytes)
        if ptr is None or ptr == 0:
            raise MemoryError("cudaHostAlloc failed")
        arr = np.ctypeslib.as_array(
            (_ctypes_type(dtype) * size).from_address(ptr)
        ).reshape(shape)
        _pinned[key] = (ptr, arr)
    return _pinned[key][1]

def _p(ptr, dtype):
    return ctypes.cast(ptr, ctypes.POINTER(dtype))

def solve(P, M, grid, coords, steps, dt):
    N, D = P.shape
    H, W = grid.shape

    # 拿 Pinned 缓冲，灌入数据（CPU->CPU 快拷贝）
    Pp = get_pinned((N, D), np.float64)
    Mp = get_pinned((D, D), np.float64)
    gridp = get_pinned((H, W), np.float64)
    coordsp = get_pinned((N, 2), np.int64)
    outp = get_pinned((H, W), np.float64)
    enerp = get_pinned((N,), np.float64)

    np.copyto(Pp, P)
    np.copyto(Mp, M)
    np.copyto(gridp, grid)
    np.copyto(coordsp, coords)

    lib.run(
        _p(Pp.ctypes.data, ctypes.c_double),
        _p(Mp.ctypes.data, ctypes.c_double),
        _p(coordsp.ctypes.data, ctypes.c_longlong),
        _p(gridp.ctypes.data, ctypes.c_double),
        _p(enerp.ctypes.data, ctypes.c_double),
        _p(outp.ctypes.data, ctypes.c_double),
        N, D, H, W, float(dt), int(steps)
    )

    # 从 Pinned 拷回普通数组返回给 eval
    final_grid = np.empty((H, W), dtype=np.float64)
    energy = np.empty(N, dtype=np.float64)
    np.copyto(final_grid, outp)
    np.copyto(energy, enerp)
    return final_grid, energy
