"""LegacyFlow V7 for one Volta GPU."""

import ctypes
import math
import os
import threading
from collections import OrderedDict
from pathlib import Path

os.environ["OMP_WAIT_POLICY"] = "ACTIVE"

try:
    _libc = ctypes.CDLL(None)
    _libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
    _libc.mallopt.restype = ctypes.c_int
    _libc.mallopt(-3, 128 << 20)
    _libc.mallopt(-1, -1)
except Exception:
    pass

_lib = ctypes.CDLL(str(Path(__file__).with_name("_legacyflow.so")))
_ptr = ctypes.c_void_p
_int = ctypes.c_int
_float = ctypes.c_float
_double = ctypes.c_double
_lib.lf_runtime_init.restype = _int
_lib.lf_softmax_rows.argtypes = [_ptr, _int, _int, _double, _ptr]
_lib.lf_pack.argtypes = [_ptr] * 5 + [_int, _int, _ptr, _ptr]
_lib.lf_pack_flash_v5.argtypes = [_ptr] * 6 + [_int, _int, _ptr, _ptr]
_lib.lf_flash_v5.argtypes = [_ptr] * 14 + [_int, _int, _ptr]
_lib.lf_check.argtypes = [_ptr, _ptr, _int, _int, _ptr, _ptr]
_lib.lf_gemm.argtypes = [_ptr] * 4 + [_int] * 4
_lib.lf_gemm_stream.argtypes = [_ptr] * 5 + [_int] * 4
_lib.lf_set_blas_stream.argtypes = [_ptr, _ptr]
_lib.lf_partition.argtypes = [_ptr] * 6 + [_int, _float, _float, _ptr]
_lib.lf_refine.argtypes = [_ptr] * 8 + [_int, _int, _double, _ptr]
_lib.lf_scatter_add.argtypes = [_ptr, _ptr, _ptr, _int, _int, _ptr]
_lib.lf_stencil_multi.argtypes = [_ptr, _ptr, _int, _int, _double, _int, _ptr]
_lib.lf_band.argtypes = [_ptr] * 6 + [_int] * 3 + [_double, _int, _int] + [_ptr] * 3
_lib.lf_band_fast.argtypes = (
    [_ptr] * 12
    + [_int] * 3
    + [_double]
    + [_int] * 4
    + [_ptr] * 3
    + [_int]
    + [_ptr]
)
_lib.lf_upload_p32.argtypes = [_ptr, _ptr, ctypes.c_long, _ptr, _ptr]
_lib.lf_widen_p32.argtypes = [_ptr, _ptr, ctypes.c_long, _ptr]
_lib.lf_upload_f64.argtypes = [_ptr, _ptr, ctypes.c_long, _ptr]
_lib.lf_upload_coords.argtypes = [_ptr, _ptr, ctypes.c_long, _ptr]
_lib.lf_precast_start.argtypes = [_ptr, _ptr] + [_int] * 5
_lib.lf_precast_start.restype = _ptr
_lib.lf_precast_cancel.argtypes = [_ptr]
_lib.lf_set_cast_threads.argtypes = [_int]
_lib.lf_preupload_small.argtypes = [_ptr, _ptr, _ptr, _int, _int, _ptr]
_lib.lf_small_grid_fast.argtypes = (
    [_ptr] * 9
    + [_int] * 3
    + [_double]
    + [_int] * 3
    + [_ptr] * 3
)
_lib.lf_small_attention.argtypes = (
    [_ptr] * 7 + [_int, _int, _double, _ptr, _ptr]
)
_lib.lf_acquire_output.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
_lib.lf_acquire_output.restype = ctypes.c_uint64
_lib.lf_release_output.argtypes = [ctypes.c_uint64]
_lib.lf_release_output.restype = None
_v150_sig = [_ptr] * 4 + [_int] * 5 + [_double] + [_ptr] * 2
_lib.lf_solve_attn_fast.argtypes = _v150_sig
_lib.lf_solve_attn_fast.restype = _int
_lib.lf_solve_hot_fast.argtypes = _v150_sig
_lib.lf_solve_hot_fast.restype = _int
_lib.lf_solve_diff_fast.argtypes = _v150_sig
_lib.lf_solve_diff_fast.restype = _int
V150_FAST = os.environ.get("LF_V150", "1") != "0"
_pywrap_solve = None
if V150_FAST and os.environ.get("LF_PYWRAP", "1") != "0":
    try:
        import _lf_pywrap as _pw
        _pw.init(str(Path(__file__).with_name("_legacyflow.so")))
        _pywrap_solve = _pw.solve_fast
    except Exception:
        _pywrap_solve = None


class _FastPinnedArray:
    __slots__ = ("_handle", "_ptr", "_shape")

    def __init__(self, handle, ptr, shape):
        self._handle = handle
        self._ptr = ptr
        self._shape = shape

    @property
    def __array_interface__(self):
        return {
            "shape": self._shape,
            "typestr": "<f8",
            "data": (self._ptr, False),
            "version": 3,
        }

    def __del__(self):
        h = self._handle
        if h:
            self._handle = 0
            try:
                _lib.lf_release_output(h)
            except Exception:
                pass


def _v150_alloc_out(shape):
    cells = 1
    for dim in shape:
        cells *= dim
    out_ptr = ctypes.c_void_p()
    handle = _lib.lf_acquire_output(cells * 8, ctypes.byref(out_ptr))
    if not handle or not out_ptr.value:
        return None, 0
    return np.asarray(_FastPinnedArray(handle, out_ptr.value, shape)), out_ptr.value
if os.environ.get("LF_SPIN", "1") != "0":
    try:
        _lib.lf_runtime_init()
    except Exception:
        pass

import numpy as np
import torch

FAST_ENABLED = os.environ.get("LF_STENCIL_FAST", "1") != "0"
FAST_VARIANT = int(os.environ.get("LF_STENCIL_VARIANT", "37"))
PIN_MODE = int(os.environ.get("LF_PIN_INPUT", "2"))
CAST_THREADS = int(os.environ.get("LF_CAST_THREADS", "1"))
BAND_OVERRIDE = int(os.environ.get("LF_BANDS", "0"))
REFINE_DISTANCE = float(os.environ.get("LF_REFINE", "7.0"))
GRAPH_ENABLED = os.environ.get("LF_CUDA_GRAPH", "1") != "0"
WORKSPACE_ENABLED = os.environ.get("LF_WORKSPACE_CACHE", "1") != "0"
POOL_ENABLED = os.environ.get("LF_PINNED_POOL", "1") != "0"
PRECAST_ENABLED = os.environ.get("LF_PRECAST", "0") != "0"
FAST_TILE_ROWS = {
    0: 44, 1: 48, 2: 52, 3: 32, 4: 64, 5: 48, 6: 80, 21: 32,
    32: 32, 37: 32, 38: 38, 39: 40, 40: 38, 41: 40, 44: 38, 45: 40,
}
FAST_DEPTHS = {
    0: 8, 1: 8, 2: 4, 3: 16, 4: 8, 5: 8, 6: 8, 21: 8,
    32: 8, 37: 8, 38: 5, 39: 4, 40: 5, 41: 4, 44: 5, 45: 4,
}
FAST_BLOCKS_PER_SM = {52: 1, 53: 1, 54: 1, 56: 3, 58: 1}
_copy_stream = None
_down_stream = None
_gate_event = None
_gate_valid_host = None
_flag_host = None
_WORKSPACE_CAP = int(os.environ.get("LF_WORKSPACE_CACHE_MB", "4096")) * 1024 * 1024
_ATTENTION_CACHE = OrderedDict()
_ATTENTION_BYTES = 0
_SMALL_ATTENTION_CACHE = OrderedDict()
_SMALL_ATTENTION_BYTES = 0
_GRID_CACHE = OrderedDict()
_GRID_BYTES = 0
_COORDS_CACHE = OrderedDict()
_COORDS_BYTES = 0
_COORDS_CAP = int(os.environ.get("LF_COORDS_CACHE_MB", "64")) * 1024 * 1024
_STAGE_CACHE = OrderedDict()
_STAGE_BYTES = 0
_STAGE_CAP = int(os.environ.get("LF_STAGE_CACHE_MB", "128")) * 1024 * 1024


def _check(status, subsystem="CUDA"):
    if status:
        raise RuntimeError(f"{subsystem} returned status {status}")


class _PinnedArray:
    __slots__ = ("_pool", "_slot", "_ptr", "_shape", "_released")

    def __init__(self, pool, slot, shape):
        self._pool = pool
        self._slot = slot
        self._ptr = slot["tensor"].data_ptr()
        self._shape = shape
        self._released = False

    @property
    def tensor(self):
        return self._slot["tensor"]

    @property
    def __array_interface__(self):
        return {
            "shape": self._shape,
            "typestr": "<f8",
            "data": (self._ptr, False),
            "version": 3,
        }

    def release(self):
        if self._released:
            return
        self._released = True
        pool = self._pool
        slot = self._slot
        self._pool = None
        self._slot = None
        if pool is not None and slot is not None:
            pool.release(slot)

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


class _PinnedPool:
    def __init__(self, capacity):
        self._capacity = capacity
        self._free = {}
        self._slots = []
        self._bytes = 0
        self._lock = threading.Lock()

    def _evict(self, needed):
        index = 0
        while self._bytes + needed > self._capacity and index < len(self._slots):
            slot = self._slots[index]
            if slot["busy"]:
                index += 1
                continue
            self._slots.pop(index)
            shape = slot["shape"]
            free_list = self._free.get(shape)
            if free_list:
                try:
                    free_list.remove(slot)
                except ValueError:
                    pass
                if not free_list:
                    self._free.pop(shape, None)
            self._bytes -= slot["size"]

    def acquire(self, shape):
        shape = tuple(int(value) for value in shape)
        cells = 1
        for value in shape:
            cells *= value
        size = cells * 8
        with self._lock:
            free_list = self._free.get(shape)
            if free_list:
                slot = free_list.pop()
                if not free_list:
                    self._free.pop(shape, None)
                slot["busy"] = True
                return _PinnedArray(self, slot, shape)
            wanted = size * 2 if size * 2 <= self._capacity else size
            if self._bytes + wanted > self._capacity:
                self._evict(wanted)
            pooled = self._bytes + size <= self._capacity
            tensor = torch.empty(shape, dtype=torch.float64, pin_memory=True)
            slot = {
                "tensor": tensor,
                "shape": shape,
                "size": size,
                "busy": True,
                "pooled": pooled,
            }
            if pooled:
                self._slots.append(slot)
                self._bytes += size
                if self._bytes + size <= self._capacity:
                    spare = {
                        "tensor": torch.empty(shape, dtype=torch.float64, pin_memory=True),
                        "shape": shape,
                        "size": size,
                        "busy": False,
                        "pooled": True,
                    }
                    self._slots.append(spare)
                    self._bytes += size
                    self._free.setdefault(shape, []).append(spare)
            return _PinnedArray(self, slot, shape)

    def release(self, slot):
        with self._lock:
            if not slot["busy"]:
                return
            slot["busy"] = False
            if slot["pooled"]:
                self._free.setdefault(slot["shape"], []).append(slot)


_PINNED_CAP = int(os.environ.get("LF_PINNED_POOL_MB", "512")) * 1024 * 1024
_PINNED_POOL = _PinnedPool(_PINNED_CAP)


def _upload(array, dtype=np.float64):
    contiguous = np.ascontiguousarray(array, dtype=dtype)
    if min(contiguous.strides) < 0:
        contiguous = contiguous.copy()
    host = torch.from_numpy(contiguous)
    return host.to("cuda", non_blocking=True)


def _download(tensor):
    if tensor.numel() == 0:
        return np.empty(tuple(tensor.shape), dtype=np.float64)
    if POOL_ENABLED and tensor.dtype == torch.float64:
        wrapper = _PINNED_POOL.acquire(tuple(tensor.shape))
        wrapper.tensor.copy_(tensor, non_blocking=True)
        return np.asarray(wrapper)
    host = torch.empty_like(tensor, device="cpu", pin_memory=True)
    host.copy_(tensor, non_blocking=True)
    return host.numpy()


def _fp64(points, queries, stream, divisor):
    count = points.shape[0]
    energy = points.new_empty(count)
    chunk = max(1, (1 << 30) // (max(1, count) * points.element_size()))
    for start in range(0, count, chunk):
        weights = queries[start:start + chunk] @ points.T
        rows = weights.shape[0]
        _check(_lib.lf_softmax_rows(weights.data_ptr(), rows, count, divisor, stream))
        values = weights @ points
        torch.sum(values.square_(), dim=1, out=energy[start:start + rows])
        del weights
    return energy


def _tensor_product(handle, left, right, transpose):
    rows, inner = left.shape
    columns = right.shape[0 if transpose else 1]
    result = left.new_empty((rows, columns), dtype=torch.float32)
    _check(_lib.lf_gemm(handle, left.data_ptr(), right.data_ptr(), result.data_ptr(),
                        rows, columns, inner, transpose), "cuBLAS")
    return result


def _upload_into(array, target, dtype):
    contiguous = np.ascontiguousarray(array, dtype=dtype)
    if contiguous.size and min(contiguous.strides) < 0:
        contiguous = contiguous.copy()
    host = torch.from_numpy(contiguous)
    target.copy_(host, non_blocking=True)


class _AttentionWorkspace:
    def __init__(self, count, features):
        device = "cuda"
        self.count = int(count)
        self.features = int(features)
        self.scale = 1.0 / math.sqrt(self.features)
        self.points32 = torch.empty((self.count, self.features), dtype=torch.float32, device=device)
        self.points64 = torch.empty((self.count, self.features), dtype=torch.float64, device=device)
        self.matrix = torch.empty((self.features, self.features), dtype=torch.float64, device=device)
        self.queries = torch.empty((self.count, self.features), dtype=torch.float64, device=device)
        self.gram = torch.empty((self.features, self.features), dtype=torch.float64, device=device)
        self.q_hi = torch.empty((self.count, self.features), dtype=torch.float16, device=device)
        self.q_lo = torch.empty((self.count, self.features), dtype=torch.float16, device=device)
        self.p_hi = torch.empty((self.count, self.features), dtype=torch.float16, device=device)
        self.p_lo = (torch.empty((self.count, self.features), dtype=torch.float16, device=device)
                     if self.features == 96 else self.p_hi)
        self.norms = torch.empty(self.count, dtype=torch.float64, device=device)
        self.valid = torch.empty(1, dtype=torch.int32, device=device)
        self.ovf = torch.empty(1, dtype=torch.int32, device=device)
        max_cands = 512 if self.features == 96 else 2048
        self.max_cands = max_cands
        self.indices = torch.empty((self.count, max_cands), dtype=torch.int16, device=device)
        self.lengths = torch.empty(self.count, dtype=torch.int32, device=device)
        self.totals = torch.empty(self.count, dtype=torch.float64, device=device)
        self.peaks = torch.empty(self.count, dtype=torch.float32, device=device)
        self.tail = torch.empty((self.count, self.features), dtype=torch.float32, device=device)
        self.energy = torch.empty(self.count, dtype=torch.float64, device=device)
        self.graph = None
        self.graph_failed = False


class _GridWorkspace:
    def __init__(self, height, width):
        device = "cuda"
        self.height = int(height)
        self.width = int(width)
        self.stride = (self.width + 3) & ~3
        self.field64 = torch.empty((self.height, self.width), dtype=torch.float64, device=device)
        self.field32 = torch.empty((self.height, self.stride), dtype=torch.float32, device=device)
        self.buffer32 = torch.empty((self.height, self.stride), dtype=torch.float32, device=device)
        self.flag = torch.empty(1, dtype=torch.int32, device=device)


class _SmallAttentionWorkspace:
    def __init__(self, count, features):
        device = "cuda"
        self.count = int(count)
        self.features = int(features)
        self.points = torch.empty((self.count, self.features), dtype=torch.float64, device=device)
        self.matrix = torch.empty((self.features, self.features), dtype=torch.float64, device=device)
        self.queries = torch.empty((self.count, self.features), dtype=torch.float64, device=device)
        self.scores = torch.empty((self.count, self.count), dtype=torch.float64, device=device)
        self.energy = torch.empty(self.count, dtype=torch.float64, device=device)


def _small_workspace_bytes(count, features):
    return 8 * (2 * count * features + features * features + count * count + count)


def _get_small_attention_workspace(count, features):
    global _SMALL_ATTENTION_BYTES
    key = (int(count), int(features))
    workspace = _SMALL_ATTENTION_CACHE.get(key)
    if workspace is not None:
        _SMALL_ATTENTION_CACHE.move_to_end(key)
        return workspace
    nbytes = _small_workspace_bytes(count, features)
    while _SMALL_ATTENTION_CACHE and _SMALL_ATTENTION_BYTES + nbytes > _WORKSPACE_CAP:
        _, old = _SMALL_ATTENTION_CACHE.popitem(last=False)
        _SMALL_ATTENTION_BYTES -= _small_workspace_bytes(old.count, old.features)
    workspace = _SmallAttentionWorkspace(count, features)
    _SMALL_ATTENTION_CACHE[key] = workspace
    _SMALL_ATTENTION_BYTES += nbytes
    return workspace


def _workspace_bytes(count, features):
    count = int(count)
    features = int(features)
    max_cands = 512 if features == 96 else 2048
    return count * (2 * max_cands + 32 * features + 32) + 16 * features * features


def _get_attention_workspace(count, features):
    global _ATTENTION_BYTES
    key = (int(count), int(features))
    workspace = _ATTENTION_CACHE.get(key)
    if workspace is not None:
        _ATTENTION_CACHE.move_to_end(key)
        return workspace
    nbytes = _workspace_bytes(count, features)
    while _ATTENTION_CACHE and _ATTENTION_BYTES + nbytes > _WORKSPACE_CAP:
        _, old = _ATTENTION_CACHE.popitem(last=False)
        _ATTENTION_BYTES -= _workspace_bytes(old.count, old.features)
    workspace = _AttentionWorkspace(count, features)
    _ATTENTION_CACHE[key] = workspace
    _ATTENTION_BYTES += nbytes
    return workspace


def _get_grid_workspace(height, width):
    global _GRID_BYTES
    key = (int(height), int(width))
    workspace = _GRID_CACHE.get(key)
    if workspace is not None:
        _GRID_CACHE.move_to_end(key)
        return workspace
    stride = (int(width) + 3) & ~3
    nbytes = int(height) * (int(width) * 8 + stride * 8) + 4
    while _GRID_CACHE and _GRID_BYTES + nbytes > _WORKSPACE_CAP:
        _, old = _GRID_CACHE.popitem(last=False)
        _GRID_BYTES -= old.height * (old.width * 8 + old.stride * 8) + 4
    workspace = _GridWorkspace(height, width)
    _GRID_CACHE[key] = workspace
    _GRID_BYTES += nbytes
    return workspace


def _upload_coords(coords, stream):
    global _COORDS_BYTES
    array = np.ascontiguousarray(coords, dtype=np.int64)
    count = int(array.shape[0])
    key = count
    buffer = _COORDS_CACHE.get(key)
    if buffer is None:
        size = count * 16
        while _COORDS_CACHE and _COORDS_BYTES + size > _COORDS_CAP:
            _, old = _COORDS_CACHE.popitem(last=False)
            _COORDS_BYTES -= old.numel() * 8
        buffer = torch.empty((count, 2), dtype=torch.int64, device="cuda")
        if _COORDS_BYTES + size <= _COORDS_CAP:
            _COORDS_CACHE[key] = buffer
            _COORDS_BYTES += size
    else:
        _COORDS_CACHE.move_to_end(key)
    _check(_lib.lf_upload_coords(array.ctypes.data, buffer.data_ptr(), count, stream))
    return buffer


def _upload_matrix(array, target, stream):
    contiguous = np.ascontiguousarray(array, dtype=np.float64)
    if contiguous.size and min(contiguous.strides) < 0:
        contiguous = contiguous.copy()
    _check(_lib.lf_upload_f64(contiguous.ctypes.data, target.data_ptr(),
                              int(contiguous.size), stream))


def _pinned_stage(shape, role):
    global _STAGE_BYTES
    shape = tuple(int(value) for value in shape)
    key = (role, shape)
    stage = _STAGE_CACHE.get(key)
    if stage is not None:
        _STAGE_CACHE.move_to_end(key)
        return stage
    cells = 1
    for value in shape:
        cells *= value
    size = cells * 4
    while _STAGE_CACHE and _STAGE_BYTES + size > _STAGE_CAP:
        _, old = _STAGE_CACHE.popitem(last=False)
        _STAGE_BYTES -= old.numel() * 4
    stage = torch.empty(shape, dtype=torch.float32, pin_memory=True)
    if _STAGE_BYTES + size <= _STAGE_CAP:
        _STAGE_CACHE[key] = stage
        _STAGE_BYTES += size
    return stage


def _start_precast(grid, steps, dt, bands):
    if not PRECAST_ENABLED or not FAST_ENABLED or PIN_MODE < 2:
        return None
    if not isinstance(grid, np.ndarray) or grid.dtype != np.float64 or not grid.flags.c_contiguous:
        return None
    height, width = grid.shape
    if not (steps >= 16 and steps % 4 == 0 and dt and height * width >= 1 << 20
            and width >= 128 and height >= 2 * steps + bands * 96):
        return None
    variant = FAST_VARIANT
    depth = FAST_DEPTHS.get(variant, 0)
    if not depth:
        return None
    if steps % depth:
        variant = 2 if steps % 4 == 0 else -1
    if variant < 0 or not FAST_TILE_ROWS.get(variant):
        return None
    _lib.lf_set_cast_threads(CAST_THREADS)
    stage = _pinned_stage((height, (width + 3) & ~3), "full")
    job = _lib.lf_precast_start(grid.ctypes.data, stage.data_ptr(), height, width,
                                steps, bands, variant)
    if not job:
        return None
    return (job, stage)


def _cancel_precast(precast):
    if precast is not None:
        _lib.lf_precast_cancel(precast[0])


def _fast_eligible(points_host, steps, dt):
    if not isinstance(points_host, np.ndarray):
        return False
    if points_host.ndim != 2 or points_host.dtype != np.float64:
        return False
    if not points_host.flags.c_contiguous:
        return False
    count, features = points_host.shape
    return (3072 <= count <= 12288 and features in (64, 96, 128)
            and 0.0 <= dt <= 0.25 and steps * dt <= 12.0)


def _resolved_fast_variant(steps):
    if not FAST_ENABLED:
        return -1
    variant = FAST_VARIANT
    depth = FAST_DEPTHS.get(variant, 0)
    if not depth:
        return -1
    if steps % depth:
        variant = 2 if steps % 4 == 0 else -1
    if variant < 0 or not FAST_TILE_ROWS.get(variant):
        return -1
    return variant


def _planned_bands(height, width, variant):
    depth = FAST_DEPTHS.get(variant, 0)
    tile_rows = FAST_TILE_ROWS.get(variant, 0)
    if not depth or not tile_rows:
        return min(8, max(2, (height + 255) // 256))
    halo = (depth + 3) & ~3
    tile_columns = 128 - 2 * halo
    across = max(1, (width + tile_columns - 1) // tile_columns)
    target_blocks = 80 * FAST_BLOCKS_PER_SM.get(variant, 2)
    down = max(1, (target_blocks + across - 1) // across)
    band_rows = down * tile_rows
    bands = (height + band_rows - 1) // band_rows
    if bands < 2:
        half_rows = (((height + 1) // 2 + tile_rows - 1) // tile_rows) * tile_rows
        band_rows = max(tile_rows, half_rows)
        bands = (height + band_rows - 1) // band_rows
    return max(2, min(16, bands))


def _small_eligible(points_host):
    if not isinstance(points_host, np.ndarray):
        return False
    if points_host.ndim != 2 or points_host.dtype != np.float64:
        return False
    if not points_host.flags.c_contiguous:
        return False
    count, features = points_host.shape
    return 0 < count <= 2048 and 0 < features <= 128


def _small_attention(workspace, points_host, matrix_host, stream):
    if matrix_host.dtype != np.float64 or not matrix_host.flags.c_contiguous:
        matrix_host = np.ascontiguousarray(matrix_host, dtype=np.float64)
    handle = torch.cuda.current_blas_handle()
    status = _lib.lf_small_attention(
        points_host.ctypes.data, matrix_host.ctypes.data,
        workspace.points.data_ptr(), workspace.matrix.data_ptr(),
        workspace.queries.data_ptr(), workspace.scores.data_ptr(),
        workspace.energy.data_ptr(), workspace.count, workspace.features,
        math.sqrt(workspace.features), handle, stream,
    )
    _check(status, "cuBLAS")
    return workspace.energy


def _load_points_fast(source, workspace, stream):
    cells = int(source.size)
    _check(_lib.lf_upload_p32(source.ctypes.data, workspace.points32.data_ptr(), cells,
                              _copy_stream.cuda_stream, stream))
    _check(_lib.lf_widen_p32(workspace.points32.data_ptr(), workspace.points64.data_ptr(),
                             cells, stream))


def _upload_points_fast(source, workspace, stream):
    _check(_lib.lf_upload_p32(source.ctypes.data, workspace.points32.data_ptr(), int(source.size),
                              _copy_stream.cuda_stream, stream))


def _run_attention_full(workspace, stream):
    _check(_lib.lf_widen_p32(workspace.points32.data_ptr(), workspace.points64.data_ptr(),
                             int(workspace.points32.numel()), stream))
    torch.mm(workspace.points64, workspace.matrix, out=workspace.queries)
    torch.mm(workspace.points64.t(), workspace.points64, out=workspace.gram)
    _check(_lib.lf_pack_flash_v5(
        workspace.queries.data_ptr(), workspace.points32.data_ptr(),
        workspace.q_hi.data_ptr(), workspace.q_lo.data_ptr(),
        workspace.p_hi.data_ptr(), workspace.p_lo.data_ptr(),
        workspace.count, workspace.features, workspace.norms.data_ptr(), stream))
    _check(_lib.lf_check(
        workspace.norms.data_ptr(), workspace.gram.data_ptr(), workspace.count,
        workspace.features, workspace.valid.data_ptr(), stream))
    _run_attention_core(workspace, stream)


def _run_attention_core(workspace, stream):
    _check(_lib.lf_flash_v5(
        workspace.queries.data_ptr(), workspace.points32.data_ptr(),
        workspace.q_hi.data_ptr(), workspace.q_lo.data_ptr(),
        workspace.p_hi.data_ptr(), workspace.p_lo.data_ptr(),
        workspace.indices.data_ptr(), workspace.lengths.data_ptr(),
        workspace.totals.data_ptr(), workspace.peaks.data_ptr(),
        workspace.tail.data_ptr(), workspace.ovf.data_ptr(),
        workspace.valid.data_ptr(), workspace.energy.data_ptr(),
        workspace.count, workspace.features, stream))


def _capture_attention_graph(workspace):
    if workspace.graph_failed:
        return False
    capture_stream = None
    current = None
    handle = None
    try:
        capture_stream = torch.cuda.Stream()
        current = torch.cuda.current_stream()
        handle = torch.cuda.current_blas_handle()
        capture_stream.wait_stream(current)
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                _run_attention_full(workspace, capture_stream.cuda_stream)
        current.wait_stream(capture_stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            _run_attention_full(workspace, capture_stream.cuda_stream)
        torch.cuda.synchronize()
        _check(_lib.lf_set_blas_stream(handle, current.cuda_stream), "cuBLAS")
        workspace.graph = graph
        return True
    except Exception:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        workspace.graph_failed = True
        workspace.graph = None
        return False
    finally:
        if current is not None:
            try:
                torch.cuda.set_stream(current)
            except Exception:
                pass
        if handle is not None and current is not None:
            try:
                _lib.lf_set_blas_stream(handle, current.cuda_stream)
            except Exception:
                pass


def _exact_energy(points_host, matrix, stream):
    points = _upload(points_host)
    queries = points @ matrix
    return _fp64(points, queries, stream, math.sqrt(points_host.shape[1]))


def _attention_workspace(workspace, points_host, grid, stream, defer_gate=False):
    global _gate_event, _gate_valid_host
    _upload_points_fast(points_host, workspace, stream)
    if GRAPH_ENABLED and WORKSPACE_ENABLED:
        if workspace.graph is None and not workspace.graph_failed:
            _capture_attention_graph(workspace)
        if workspace.graph is not None:
            workspace.graph.replay()
        else:
            _run_attention_full(workspace, stream)
    else:
        _run_attention_full(workspace, stream)
    if _gate_event is None:
        _gate_event = torch.cuda.Event()
        _gate_valid_host = torch.empty(1, dtype=torch.int32, pin_memory=True)
    _gate_valid_host.copy_(workspace.valid, non_blocking=True)
    _gate_event.record()
    if not defer_gate:
        _gate_event.synchronize()
        if not int(_gate_valid_host[0]):
            return _exact_energy(points_host, workspace.matrix, stream)
    return workspace.energy


def _mixed(points32, points64, queries, grid, stream, scale):
    global _gate_event, _gate_valid_host
    count, features = points32.shape
    joined = points64.new_empty((count, 3 * features), dtype=torch.float16)
    keys = torch.empty_like(joined)
    source = torch.empty_like(points32, dtype=torch.float16)
    norms = points64.new_empty(count)
    _check(_lib.lf_pack(queries.data_ptr(), points32.data_ptr(), joined.data_ptr(), keys.data_ptr(),
                        source.data_ptr(), count, features, norms.data_ptr(), stream))
    gram = points64.T @ points64
    valid = torch.empty(1, dtype=torch.int32, device="cuda")
    _check(_lib.lf_check(norms.data_ptr(), gram.data_ptr(), count, features,
                         valid.data_ptr(), stream))
    if _gate_event is None:
        _gate_event = torch.cuda.Event()
        _gate_valid_host = torch.empty(1, dtype=torch.int32, pin_memory=True)
    _gate_valid_host.copy_(valid, non_blocking=True)
    _gate_event.record()

    handle = torch.cuda.current_blas_handle()
    scores = _tensor_product(handle, joined, keys, True)
    weights = torch.empty_like(scores, dtype=torch.float16)
    indices = torch.empty_like(scores, dtype=torch.int16)
    lengths = points64.new_empty(count, dtype=torch.int32)
    totals = points64.new_empty(count)
    peaks = points64.new_empty(count, dtype=torch.float32)
    _check(_lib.lf_partition(scores.data_ptr(), weights.data_ptr(), indices.data_ptr(),
                             lengths.data_ptr(), totals.data_ptr(), peaks.data_ptr(), count, scale,
                             REFINE_DISTANCE, stream))
    tail = _tensor_product(handle, weights, source, False)
    energy = points64.new_empty(count)
    _check(_lib.lf_refine(queries.data_ptr(), points32.data_ptr(), indices.data_ptr(), lengths.data_ptr(),
                          totals.data_ptr(), peaks.data_ptr(), tail.data_ptr(), energy.data_ptr(),
                          count, features, scale, stream))
    _gate_event.synchronize()
    if not int(_gate_valid_host[0]):
        return None
    return energy


def _attention(points_host, matrix, grid, steps, dt, stream):
    count, features = points_host.shape
    divisor = math.sqrt(features)
    eligible = (isinstance(points_host, np.ndarray) and points_host.dtype == np.float64
                and points_host.flags.c_contiguous
                and 3072 <= count <= 12288 and features in (64, 96, 128)
                and 0.0 <= dt <= 0.25 and steps * dt <= 12.0)
    if eligible:
        points32 = torch.empty(points_host.shape, dtype=torch.float32, device="cuda")
        _check(_lib.lf_upload_p32(points_host.ctypes.data, points32.data_ptr(), int(points_host.size),
                                  _copy_stream.cuda_stream, stream))
        points64 = torch.empty(points_host.shape, dtype=torch.float64, device="cuda")
        _check(_lib.lf_widen_p32(points32.data_ptr(), points64.data_ptr(), int(points_host.size), stream))
        queries = points64 @ matrix
        energy = _mixed(points32, points64, queries, grid, stream, 1.0 / divisor)
        if energy is not None:
            return energy
        points = _upload(points_host)
        queries = points @ matrix
        return _fp64(points, queries, stream, divisor)
    points = _upload(points_host)
    queries = points @ matrix
    return _fp64(points, queries, stream, divisor)


def _banded(grid, positions, energy, steps, dt, bands, current, variant=None, pin_mode=None,
            precast=None):
    global _down_stream, _flag_host
    if _down_stream is None:
        _down_stream = torch.cuda.Stream()
    source = np.ascontiguousarray(grid, dtype=np.float64)
    height, width = source.shape
    if WORKSPACE_ENABLED:
        grid_workspace = _get_grid_workspace(height, width)
        field = grid_workspace.field64
        field32 = grid_workspace.field32
        buffer32 = grid_workspace.buffer32
        flag = grid_workspace.flag
    else:
        grid_workspace = None
        stride = (width + 3) & ~3
        with torch.cuda.stream(_copy_stream):
            field = torch.empty(source.shape, dtype=torch.float64, device="cuda")
            field32 = torch.empty((height, stride), dtype=torch.float32, device="cuda")
            buffer32 = torch.empty_like(field32)
        field.record_stream(current)
        field32.record_stream(current)
        buffer32.record_stream(current)
        current.wait_stream(_copy_stream)
        flag = None
    if POOL_ENABLED:
        output_wrapper = _PINNED_POOL.acquire((height, width))
        output = output_wrapper.tensor
    else:
        output_wrapper = None
        output = torch.empty_like(field, device="cpu", pin_memory=True)
    pin = PIN_MODE if pin_mode is None else pin_mode
    fast_variant = FAST_VARIANT if variant is None else variant
    fast_depth = FAST_DEPTHS.get(fast_variant, 0)
    if not fast_depth:
        fast_variant = -1
    elif steps % fast_depth:
        fast_variant = 2 if steps % 4 == 0 else -1
    if FAST_ENABLED and fast_variant >= 0:
        _lib.lf_set_cast_threads(CAST_THREADS)
        if flag is None:
            flag = torch.empty(1, dtype=torch.int32, device="cuda")
        stage = None
        stage0 = 0
        stage1 = 0
        precast_job = 0
        stage_out = None
        stage_out0 = 0
        stage_out1 = 0
        fast_tile_rows = FAST_TILE_ROWS.get(fast_variant, 0)
        if pin >= 2 and fast_tile_rows:
            if precast is not None:
                precast_job, stage = precast
                stage0 = stage.data_ptr()
            else:
                sub_rows = 64 if width >= 1800 else 128
                stage_rows = ((height - 1) // (bands * fast_tile_rows) + 1) * fast_tile_rows
                stage_rows = min(stage_rows, sub_rows)
                stride = (width + 3) & ~3
                stage = _pinned_stage((2, stage_rows, stride), "in")
                stage0 = stage.data_ptr()
                stage1 = stage0 + stage_rows * stride * 4
            if pin == 3:
                stage_out = _pinned_stage((4, stage_rows, stride), "out")
                stage_out0 = stage_out.data_ptr()
                stage_out1 = stage_out0 + stage_rows * stride * 4
        status = _lib.lf_band_fast(
            source.ctypes.data,
            output.data_ptr(),
            field.data_ptr(),
            field32.data_ptr(),
            buffer32.data_ptr(),
            flag.data_ptr(),
            stage0,
            stage1,
            stage_out0,
            stage_out1,
            energy.data_ptr(),
            positions.data_ptr(),
            len(energy),
            *source.shape,
            dt,
            steps,
            bands,
            fast_variant,
            pin,
            current.cuda_stream,
            _copy_stream.cuda_stream,
            _down_stream.cuda_stream,
            1 if (GRAPH_ENABLED and WORKSPACE_ENABLED) else 0,
            precast_job,
        )
        _check(status)
        if _flag_host is None:
            _flag_host = torch.empty(1, dtype=torch.int32, pin_memory=True)
        _flag_host.copy_(flag, non_blocking=True)
        final_energy = _download(energy)
        current.synchronize()
        if int(_flag_host[0]) <= max(16384, (height * width) // 4):
            return (np.asarray(output_wrapper) if output_wrapper is not None
                    else output.numpy()), final_energy
    buffer = torch.empty_like(field)
    status = _lib.lf_band(source.ctypes.data, output.data_ptr(), field.data_ptr(), buffer.data_ptr(),
                          energy.data_ptr(), positions.data_ptr(), len(energy), *source.shape, dt, steps,
                          bands, current.cuda_stream, _copy_stream.cuda_stream, _down_stream.cuda_stream)
    if status:
        torch.cuda.synchronize()
        _check(status)
    final_energy = _download(energy)
    current.synchronize()
    return (np.asarray(output_wrapper) if output_wrapper is not None
            else output.numpy()), final_energy


def _direct_grid(grid, energy, positions, steps, dt, current):
    global _copy_stream
    with torch.cuda.stream(_copy_stream):
        field = _upload(grid)
    field.record_stream(current)
    current.wait_stream(_copy_stream)
    _check(_lib.lf_scatter_add(field.data_ptr(), energy.data_ptr(), positions.data_ptr(),
                               len(energy), grid.shape[1], current.cuda_stream))
    if steps and dt:
        buffer = torch.empty_like(field)
        remaining = int(steps)
        while remaining > 0:
            batch = 4 if remaining >= 4 and min(grid.shape) >= 16 else 1
            _check(_lib.lf_stencil_multi(field.data_ptr(), buffer.data_ptr(),
                                         grid.shape[0], grid.shape[1], dt, batch,
                                         current.cuda_stream))
            field, buffer = buffer, field
            remaining -= batch
    final_grid = _download(field)
    final_energy = _download(energy)
    current.synchronize()
    return final_grid, final_energy


def _small_grid_fast(grid, positions, energy, steps, dt, current, variant=44, preuploaded=0,
                     grid_workspace=None, stage=None):
    global _down_stream, _flag_host
    if _down_stream is None:
        _down_stream = torch.cuda.Stream()
    source = np.ascontiguousarray(grid, dtype=np.float64)
    height, width = source.shape
    if grid_workspace is None:
        grid_workspace = _get_grid_workspace(height, width)
    if stage is None:
        stage = _pinned_stage((height, (width + 3) & ~3), "small_in")
    if POOL_ENABLED:
        output_wrapper = _PINNED_POOL.acquire((height, width))
        output = output_wrapper.tensor
    else:
        output_wrapper = None
        output = torch.empty((height, width), dtype=torch.float64, pin_memory=True)
    status = _lib.lf_small_grid_fast(
        source.ctypes.data,
        output.data_ptr(),
        grid_workspace.field64.data_ptr(),
        grid_workspace.field32.data_ptr(),
        grid_workspace.buffer32.data_ptr(),
        grid_workspace.flag.data_ptr(),
        stage.data_ptr(),
        energy.data_ptr(),
        positions.data_ptr(),
        len(energy),
        height,
        width,
        dt,
        steps,
        variant,
        int(preuploaded),
        current.cuda_stream,
        _copy_stream.cuda_stream,
        _down_stream.cuda_stream,
    )
    _check(status)
    if _flag_host is None:
        _flag_host = torch.empty(1, dtype=torch.int32, pin_memory=True)
    _flag_host.copy_(grid_workspace.flag, non_blocking=True)
    final_energy = _download(energy)
    current.synchronize()
    if int(_flag_host[0]) <= max(16384, (height * width) // 4):
        return (np.asarray(output_wrapper) if output_wrapper is not None
                else output.numpy()), final_energy
    return _direct_grid(grid, energy, positions, steps, dt, current)


def _try_v150(P, M, grid, coords, steps, dt):
    if not (V150_FAST and FAST_ENABLED and WORKSPACE_ENABLED and GRAPH_ENABLED and POOL_ENABLED):
        return None
    if not (type(P) is np.ndarray and type(M) is np.ndarray
            and type(grid) is np.ndarray and type(coords) is np.ndarray):
        return None
    if (P.ndim != 2 or M.ndim != 2 or grid.ndim != 2 or coords.ndim != 2
            or P.dtype != np.float64 or M.dtype != np.float64
            or grid.dtype != np.float64 or coords.dtype != np.int64):
        return None
    if not (P.flags.c_contiguous and M.flags.c_contiguous
            and grid.flags.c_contiguous and coords.flags.c_contiguous):
        return None
    if not (0.0 < dt <= 0.25 and steps > 0 and steps * dt <= 12.0):
        return None
    count, features = P.shape
    height, width = grid.shape
    if M.shape != (features, features) or coords.shape != (count, 2):
        return None
    if (3072 <= count <= 12288 and features in (64, 96, 128)
            and steps % 5 == 0 and height * width <= (1 << 20)
            and width >= 128 and height >= 128 and height >= 2 * steps):
        out_g, gp = _v150_alloc_out((height, width))
        out_e, ep = _v150_alloc_out((count,))
        if gp and ep:
            st = _lib.lf_solve_attn_fast(
                P.ctypes.data, M.ctypes.data, grid.ctypes.data, coords.ctypes.data,
                count, features, height, width, int(steps), float(dt), gp, ep)
            if st == 0:
                return out_g, out_e
    elif (3072 <= count <= 12288 and features in (64, 96, 128)
            and steps >= 16 and steps % 16 == 0 and height * width >= (1 << 20)
            and width >= 128 and height >= 2 * steps + 2 * 144):
        out_g, gp = _v150_alloc_out((height, width))
        out_e, ep = _v150_alloc_out((count,))
        if gp and ep:
            st = _lib.lf_solve_hot_fast(
                P.ctypes.data, M.ctypes.data, grid.ctypes.data, coords.ctypes.data,
                count, features, height, width, int(steps), float(dt), gp, ep)
            if st == 0:
                return out_g, out_e
    elif (0 < count <= 2048 and 0 < features <= 128
            and steps >= 16 and steps % 16 == 0 and height * width >= (1 << 20)
            and width >= 128 and height >= 2 * steps + 2 * 144):
        out_g, gp = _v150_alloc_out((height, width))
        out_e, ep = _v150_alloc_out((count,))
        if gp and ep:
            st = _lib.lf_solve_diff_fast(
                P.ctypes.data, M.ctypes.data, grid.ctypes.data, coords.ctypes.data,
                count, features, height, width, int(steps), float(dt), gp, ep)
            if st == 0:
                return out_g, out_e
    return None


def solve(P, M, grid, coords, steps, dt):
    global _copy_stream, _gate_event, _gate_valid_host
    if _pywrap_solve is not None:
        fast = _pywrap_solve(P, M, grid, coords, steps, dt)
        if fast is not None:
            return fast
    fast = _try_v150(P, M, grid, coords, steps, dt)
    if fast is not None:
        return fast
    if _copy_stream is None:
        _copy_stream = torch.cuda.Stream()
    current = torch.cuda.current_stream()
    stream = current.cuda_stream
    height, width = grid.shape
    fast_variant = _resolved_fast_variant(steps)
    bands = (_planned_bands(height, width, fast_variant) if fast_variant >= 0
             else min(8, max(2, (height + 255) // 256)))
    if BAND_OVERRIDE > 0:
        bands = BAND_OVERRIDE
    banded = (steps >= 16 and steps % 4 == 0 and dt and height * width >= 1 << 20
              and width >= 128 and height >= 2 * steps + bands * 96)
    precast = _start_precast(grid, steps, dt, bands) if banded else None
    try:
        positions = _upload_coords(coords, stream)
        defer_gate = False
        preuploaded_small = 0
        small_ws = None
        small_stage = None
        small_fast = (
            not banded and FAST_ENABLED and PIN_MODE >= 2 and steps % 5 == 0 and steps > 0
            and height * width <= 1 << 20 and width >= 128 and height >= 128
            and height >= 2 * steps
        )
        if WORKSPACE_ENABLED and _fast_eligible(P, steps, dt):
            workspace = _get_attention_workspace(P.shape[0], P.shape[1])
            _upload_matrix(M, workspace.matrix, stream)
            matrix = workspace.matrix
            energy = _attention_workspace(workspace, P, grid, stream, defer_gate=True)
            defer_gate = True
            if small_fast and isinstance(grid, np.ndarray) and grid.dtype == np.float64 and grid.flags.c_contiguous:
                small_ws = _get_grid_workspace(height, width)
                small_stage = _pinned_stage((height, (width + 3) & ~3), "small_in")
                st = _lib.lf_preupload_small(
                    grid.ctypes.data, small_stage.data_ptr(), small_ws.field32.data_ptr(),
                    height, width, _copy_stream.cuda_stream)
                _check(st)
                preuploaded_small = 1
        elif WORKSPACE_ENABLED and _small_eligible(P):
            workspace = _get_small_attention_workspace(P.shape[0], P.shape[1])
            energy = _small_attention(workspace, P, M, stream)
        else:
            matrix = _upload(M)
            energy = _attention(P, matrix, grid, steps, dt, stream)
        small_fast = small_fast and defer_gate
        if banded:
            final_grid, final_energy = _banded(
                grid, positions, energy, steps, dt, bands, current, precast=precast)
        elif small_fast:
            final_grid, final_energy = _small_grid_fast(
                grid, positions, energy, steps, dt, current, variant=44,
                preuploaded=preuploaded_small, grid_workspace=small_ws, stage=small_stage)
        else:
            final_grid, final_energy = _direct_grid(grid, energy, positions, steps, dt, current)
        if defer_gate:
            _gate_event.synchronize()
            if not int(_gate_valid_host[0]):
                del final_grid, final_energy
                energy = _exact_energy(P, matrix, stream)
                if banded:
                    final_grid, final_energy = _banded(
                        grid, positions, energy, steps, dt, bands, current, precast=precast)
                elif small_fast:
                    final_grid, final_energy = _small_grid_fast(
                        grid, positions, energy, steps, dt, current, variant=44,
                        preuploaded=0, grid_workspace=small_ws, stage=small_stage)
                else:
                    final_grid, final_energy = _direct_grid(
                        grid, energy, positions, steps, dt, current)
        return final_grid, final_energy
    finally:
        _cancel_precast(precast)
