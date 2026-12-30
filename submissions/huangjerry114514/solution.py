"""Operation LegacyFlow solver.

The three stages use one compute stream and one input-copy stream:
  1. Particle energy: cuBLAS FP64 GEMMs plus a row softmax.
  2. Deposit: FP64 atomicAdd, so duplicate coordinates accumulate.
  3. Diffusion: 4/5/6/8 Jacobi steps per shared-memory tile pass, replayed by
     a CUDA Graph.
The large grid upload overlaps attention, and finalized arrays use reusable
pinned buffers to avoid a second device-to-host copy.

On Volta the module measures diffusion radii at import time and selects a
score-tile height on the first large attention call. Both are cached tuning
choices for the device and shape, never input or output data.

A conservative FP64 rounding bound detects inputs where GEMM reassociation
could change a softmax weight. Those inputs are recomputed in the exact
left-to-right order used by legacy_sim.py.
"""

import ctypes as ct
import math
import os
import sys
import weakref
from pathlib import Path

import numpy as np


_DLL_DIRECTORIES = []
_ENGINE = None


def _package_bin(package):
    roots = [
        Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / package / "bin",
        Path(sys.prefix) / "lib" / "python" / (
            f"python{sys.version_info.major}.{sys.version_info.minor}"
        ) / "site-packages" / "nvidia" / package / "bin",
    ]
    for root in roots:
        if root.is_dir():
            return root
    return None


def _load_native_libraries():
    """Return (driver, nvrtc, cublas), finding pip-provided CUDA on Windows."""
    if os.name == "nt":
        for package in ("cuda_nvrtc", "cublas"):
            directory = _package_bin(package)
            if directory is not None:
                os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
                try:
                    _DLL_DIRECTORIES.append(os.add_dll_directory(str(directory)))
                except (AttributeError, OSError):
                    pass

        driver = ct.WinDLL("nvcuda.dll")
        nvrtc_dir = _package_bin("cuda_nvrtc")
        cublas_dir = _package_bin("cublas")
        nvrtc = None
        if nvrtc_dir is not None:
            candidates = sorted(
                p for p in nvrtc_dir.glob("nvrtc64_*.dll") if ".alt." not in p.name
            )
            if candidates:
                nvrtc = ct.WinDLL(str(candidates[0]))
        if nvrtc is None:
            nvrtc = ct.WinDLL("nvrtc64_120_0.dll")

        cublas = None
        if cublas_dir is not None:
            lt = cublas_dir / "cublasLt64_12.dll"
            if lt.exists():
                _DLL_DIRECTORIES.append(ct.WinDLL(str(lt)))
            candidates = sorted(cublas_dir.glob("cublas64_*.dll"))
            if candidates:
                cublas = ct.WinDLL(str(candidates[0]))
        if cublas is None:
            cublas = ct.WinDLL("cublas64_12.dll")
        return driver, nvrtc, cublas

    driver = ct.CDLL("libcuda.so.1")
    home = os.environ.get("CUDA_HOME")
    prefixes = [Path(home) / "lib64"] if home else []
    prefixes.extend([Path("/usr/local/cuda/lib64"), Path("/usr/local/cuda-12.4/lib64")])

    def open_library(names):
        candidates = list(names)
        for prefix in prefixes:
            candidates.extend(str(prefix / name) for name in names)
        last_error = None
        for name in candidates:
            try:
                return ct.CDLL(name)
            except OSError as exc:
                last_error = exc
        raise OSError(f"Could not load any of {names}: {last_error}")

    nvrtc = open_library(("libnvrtc.so.12", "libnvrtc.so"))
    try:
        open_library(("libcublasLt.so.12", "libcublasLt.so"))
    except OSError:
        pass
    cublas = open_library(("libcublas.so.12", "libcublas.so"))
    return driver, nvrtc, cublas


def _bind_functions(driver, nvrtc, cublas):
    size_t = ct.c_size_t
    ptr = ct.c_void_p
    u64 = ct.c_uint64
    i32 = ct.c_int
    dbl = ct.c_double

    driver.cuInit.argtypes = [ct.c_uint]
    driver.cuInit.restype = i32
    driver.cuDeviceGet.argtypes = [ct.POINTER(i32), i32]
    driver.cuDeviceGet.restype = i32
    driver.cuDevicePrimaryCtxRetain.argtypes = [ct.POINTER(ptr), i32]
    driver.cuDevicePrimaryCtxRetain.restype = i32
    driver.cuCtxSetCurrent.argtypes = [ptr]
    driver.cuCtxSetCurrent.restype = i32
    driver.cuDeviceGetAttribute.argtypes = [ct.POINTER(i32), i32, i32]
    driver.cuDeviceGetAttribute.restype = i32
    driver.cuGetErrorString.argtypes = [i32, ct.POINTER(ct.c_char_p)]
    driver.cuGetErrorString.restype = i32

    driver.cuModuleLoadData.argtypes = [ct.POINTER(ptr), ptr]
    driver.cuModuleLoadData.restype = i32
    driver.cuModuleGetFunction.argtypes = [ct.POINTER(ptr), ptr, ct.c_char_p]
    driver.cuModuleGetFunction.restype = i32

    driver.cuMemAlloc_v2.argtypes = [ct.POINTER(u64), size_t]
    driver.cuMemAlloc_v2.restype = i32
    driver.cuMemFree_v2.argtypes = [u64]
    driver.cuMemFree_v2.restype = i32
    driver.cuMemHostAlloc.argtypes = [ct.POINTER(ptr), size_t, ct.c_uint]
    driver.cuMemHostAlloc.restype = i32
    driver.cuMemFreeHost.argtypes = [ptr]
    driver.cuMemFreeHost.restype = i32
    driver.cuMemcpyHtoDAsync_v2.argtypes = [u64, ptr, size_t, ptr]
    driver.cuMemcpyHtoDAsync_v2.restype = i32
    driver.cuMemcpyDtoHAsync_v2.argtypes = [ptr, u64, size_t, ptr]
    driver.cuMemcpyDtoHAsync_v2.restype = i32
    driver.cuMemsetD8Async.argtypes = [u64, ct.c_ubyte, size_t, ptr]
    driver.cuMemsetD8Async.restype = i32

    driver.cuStreamCreate.argtypes = [ct.POINTER(ptr), ct.c_uint]
    driver.cuStreamCreate.restype = i32
    driver.cuStreamSynchronize.argtypes = [ptr]
    driver.cuStreamSynchronize.restype = i32
    driver.cuEventCreate.argtypes = [ct.POINTER(ptr), ct.c_uint]
    driver.cuEventCreate.restype = i32
    driver.cuEventRecord.argtypes = [ptr, ptr]
    driver.cuEventRecord.restype = i32
    driver.cuEventSynchronize.argtypes = [ptr]
    driver.cuEventSynchronize.restype = i32
    driver.cuEventElapsedTime.argtypes = [ct.POINTER(ct.c_float), ptr, ptr]
    driver.cuEventElapsedTime.restype = i32
    driver.cuEventDestroy_v2.argtypes = [ptr]
    driver.cuEventDestroy_v2.restype = i32
    driver.cuStreamBeginCapture.argtypes = [ptr, i32]
    driver.cuStreamBeginCapture.restype = i32
    driver.cuStreamEndCapture.argtypes = [ptr, ct.POINTER(ptr)]
    driver.cuStreamEndCapture.restype = i32
    driver.cuGraphInstantiateWithFlags.argtypes = [ct.POINTER(ptr), ptr, ct.c_ulonglong]
    driver.cuGraphInstantiateWithFlags.restype = i32
    driver.cuGraphLaunch.argtypes = [ptr, ptr]
    driver.cuGraphLaunch.restype = i32
    driver.cuGraphDestroy.argtypes = [ptr]
    driver.cuGraphDestroy.restype = i32
    driver.cuGraphExecDestroy.argtypes = [ptr]
    driver.cuGraphExecDestroy.restype = i32
    driver.cuStreamWaitEvent.argtypes = [ptr, ptr, ct.c_uint]
    driver.cuStreamWaitEvent.restype = i32
    driver.cuLaunchKernel.argtypes = [
        ptr,
        ct.c_uint, ct.c_uint, ct.c_uint,
        ct.c_uint, ct.c_uint, ct.c_uint,
        ct.c_uint, ptr, ct.POINTER(ptr), ct.POINTER(ptr),
    ]
    driver.cuLaunchKernel.restype = i32

    nvrtc.nvrtcCreateProgram.argtypes = [
        ct.POINTER(ptr), ct.c_char_p, ct.c_char_p, i32,
        ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_char_p),
    ]
    nvrtc.nvrtcCreateProgram.restype = i32
    nvrtc.nvrtcCompileProgram.argtypes = [ptr, i32, ct.POINTER(ct.c_char_p)]
    nvrtc.nvrtcCompileProgram.restype = i32
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ptr, ct.POINTER(size_t)]
    nvrtc.nvrtcGetProgramLogSize.restype = i32
    nvrtc.nvrtcGetProgramLog.argtypes = [ptr, ct.c_char_p]
    nvrtc.nvrtcGetProgramLog.restype = i32
    nvrtc.nvrtcGetCUBINSize.argtypes = [ptr, ct.POINTER(size_t)]
    nvrtc.nvrtcGetCUBINSize.restype = i32
    nvrtc.nvrtcGetCUBIN.argtypes = [ptr, ptr]
    nvrtc.nvrtcGetCUBIN.restype = i32
    nvrtc.nvrtcDestroyProgram.argtypes = [ct.POINTER(ptr)]
    nvrtc.nvrtcDestroyProgram.restype = i32

    cublas.cublasCreate_v2.argtypes = [ct.POINTER(ptr)]
    cublas.cublasCreate_v2.restype = i32
    cublas.cublasSetStream_v2.argtypes = [ptr, ptr]
    cublas.cublasSetStream_v2.restype = i32
    cublas.cublasDgemm_v2.argtypes = [
        ptr, i32, i32, i32, i32, i32,
        ct.POINTER(dbl), ptr, i32, ptr, i32,
        ct.POINTER(dbl), ptr, i32,
    ]
    cublas.cublasDgemm_v2.restype = i32


def _driver_error(driver, code):
    text = ct.c_char_p()
    try:
        driver.cuGetErrorString(code, ct.byref(text))
        message = text.value.decode() if text.value else "unknown error"
    except Exception:
        message = "unknown error"
    return RuntimeError(f"CUDA driver error {code}: {message}")


_KERNEL_NAMES = (
    "softmax_rows",
    "softmax_rows_fast4",
    "energy_rows",
    "ordered_scores",
    "ordered_softmax",
    "ordered_values",
    "deposit",
    "grid_negative",
    "diffuse_r4",
    "diffuse_r5",
    "diffuse_r6",
    "diffuse_r8",
    "fill_probe",
    "diffuse_once",
)


class _Engine:
    def __init__(self):
        driver, nvrtc, cublas = _load_native_libraries()
        _bind_functions(driver, nvrtc, cublas)
        self.driver = driver
        self.nvrtc = nvrtc
        self.cublas = cublas
        self.device_buffers = {}
        self.host_buffers = {}
        self.module = ct.c_void_p()
        self.blas_handle = ct.c_void_p()
        self.stream = ct.c_void_p()
        self.copy_stream = ct.c_void_p()
        self.inputs_ready = ct.c_void_p()
        self.output_blocks = []
        self.output_pool_bytes = 0
        self.output_pool_limit = 512 * 1024 * 1024
        self.radius = 8
        self.radius_scores = {}
        self.radius_by_shape = {}
        self.graph_cache = {}
        self.tile_choices = {}
        self.major = 0
        self.l2_bytes = 0
        self._initialize()

    def _check(self, code):
        if code != 0:
            raise _driver_error(self.driver, code)

    def _initialize(self):
        self._check(self.driver.cuInit(0))
        device = ct.c_int()
        self._check(self.driver.cuDeviceGet(ct.byref(device), 0))
        context = ct.c_void_p()
        self._check(self.driver.cuDevicePrimaryCtxRetain(ct.byref(context), device))
        self._check(self.driver.cuCtxSetCurrent(context))

        major = ct.c_int()
        minor = ct.c_int()
        self._check(self.driver.cuDeviceGetAttribute(ct.byref(major), 75, device))
        self._check(self.driver.cuDeviceGetAttribute(ct.byref(minor), 76, device))
        self.arch = f"sm_{major.value}{minor.value}"
        self.major = major.value
        l2 = ct.c_int()
        if self.driver.cuDeviceGetAttribute(ct.byref(l2), 38, device) == 0:
            self.l2_bytes = l2.value

        self._check(self.driver.cuStreamCreate(ct.byref(self.stream), 1))
        self._check(self.driver.cuStreamCreate(ct.byref(self.copy_stream), 1))
        self._check(self.driver.cuEventCreate(ct.byref(self.inputs_ready), 0))
        self._check(self.cublas.cublasCreate_v2(ct.byref(self.blas_handle)))
        self._check(self.cublas.cublasSetStream_v2(self.blas_handle, self.stream))

        source = Path(__file__).with_name("kernel.cu").read_bytes()
        program = ct.c_void_p()
        self._check(self.nvrtc.nvrtcCreateProgram(
            ct.byref(program), source, b"legacyflow.cu", 0, None, None
        ))
        options = [
            b"--std=c++17",
            ("--gpu-architecture=" + self.arch).encode("ascii"),
        ]
        option_array = (ct.c_char_p * len(options))(*options)
        compile_code = self.nvrtc.nvrtcCompileProgram(
            program, len(options), option_array
        )
        log = b""
        log_size = ct.c_size_t()
        if self.nvrtc.nvrtcGetProgramLogSize(program, ct.byref(log_size)) == 0 and log_size.value > 1:
            log_buffer = ct.create_string_buffer(log_size.value)
            self.nvrtc.nvrtcGetProgramLog(program, log_buffer)
            log = log_buffer.value
        if compile_code != 0:
            self.nvrtc.nvrtcDestroyProgram(ct.byref(program))
            raise RuntimeError(
                f"NVRTC failed for {self.arch} (code {compile_code}):\n"
                + log.decode(errors="replace")
            )

        cubin_size = ct.c_size_t()
        self._check(self.nvrtc.nvrtcGetCUBINSize(program, ct.byref(cubin_size)))
        cubin = (ct.c_char * cubin_size.value)()
        self._check(self.nvrtc.nvrtcGetCUBIN(program, ct.cast(cubin, ct.c_void_p)))
        self.nvrtc.nvrtcDestroyProgram(ct.byref(program))

        self._check(self.driver.cuModuleLoadData(
            ct.byref(self.module), ct.cast(cubin, ct.c_void_p)
        ))
        self.functions = {}
        for name in _KERNEL_NAMES:
            function = ct.c_void_p()
            self._check(self.driver.cuModuleGetFunction(
                ct.byref(function), self.module, name.encode("ascii")
            ))
            self.functions[name] = function

        requested_radius = os.environ.get("LEGACYFLOW_DIFFUSE_RADIUS")
        if requested_radius is not None:
            chosen = int(requested_radius)
            if chosen not in (4, 5, 6, 8):
                raise ValueError("LEGACYFLOW_DIFFUSE_RADIUS must be 4, 5, 6 or 8")
            self.radius = chosen
        elif major.value == 7 or os.environ.get("LEGACYFLOW_FORCE_AUTOTUNE") == "1":
            try:
                self.radius = self._autotune_diffusion()
            except Exception:
                self.radius = 5 if major.value == 7 else 8
        else:
            self.radius = 8

    def _autotune_diffusion(self):
        """Measure temporal-block radii on the actual GPU during import."""
        candidates = (4, 5, 6, 8)
        shapes = ((512, 512, 10), (1511, 1523, 80), (2048, 2048, 160))
        dt = 0.05
        maximum_cells = max(h * w for h, w, _ in shapes)
        buffer_a = ct.c_uint64()
        buffer_b = ct.c_uint64()
        self._check(self.driver.cuMemAlloc_v2(
            ct.byref(buffer_a), maximum_cells * 8
        ))
        self._check(self.driver.cuMemAlloc_v2(
            ct.byref(buffer_b), maximum_cells * 8
        ))
        start = ct.c_void_p()
        end = ct.c_void_p()
        self._check(self.driver.cuEventCreate(ct.byref(start), 0))
        self._check(self.driver.cuEventCreate(ct.byref(end), 0))
        totals = {radius: 0.0 for radius in candidates}
        try:
            for h, w, steps in shapes:
                cells = h * w
                grid = ((w + 31) // 32, (h + 31) // 32, 1)
                once_grid = ((w + 31) // 32, (h + 7) // 8, 1)
                shape_scores = {}
                for radius in candidates:
                    samples = []
                    for repeat in range(4):
                        seed = 1000 * radius + 37 * repeat + h
                        self.launch(
                            "fill_probe", ((cells + 255) // 256, 1, 1),
                            (256, 1, 1),
                            [
                                ct.c_uint64(buffer_a.value),
                                ct.c_uint64(cells), ct.c_uint(seed),
                            ],
                        )
                        self._check(self.driver.cuEventRecord(start, self.stream))
                        current = buffer_a.value
                        other = buffer_b.value
                        remaining = steps
                        while remaining >= radius:
                            self.launch(
                                f"diffuse_r{radius}", grid, (32, 16, 1),
                                [
                                    ct.c_uint64(current), ct.c_uint64(other),
                                    ct.c_int(h), ct.c_int(w), ct.c_double(dt),
                                ],
                            )
                            current, other = other, current
                            remaining -= radius
                        while remaining > 0:
                            self.launch(
                                "diffuse_once", once_grid, (32, 8, 1),
                                [
                                    ct.c_uint64(current), ct.c_uint64(other),
                                    ct.c_int(h), ct.c_int(w), ct.c_double(dt),
                                ],
                            )
                            current, other = other, current
                            remaining -= 1
                        self._check(self.driver.cuEventRecord(end, self.stream))
                        self._check(self.driver.cuEventSynchronize(end))
                        elapsed = ct.c_float()
                        self._check(self.driver.cuEventElapsedTime(
                            ct.byref(elapsed), start, end
                        ))
                        if repeat > 0:
                            samples.append(float(elapsed.value))
                    samples.sort()
                    totals[radius] += samples[1]
                    shape_scores[radius] = samples[1]
                self.radius_by_shape[(h, w, steps, dt)] = min(
                    shape_scores, key=shape_scores.get
                )
            self.radius_scores = dict(totals)
            return min(totals, key=totals.get)
        finally:
            self.driver.cuEventDestroy_v2(start)
            self.driver.cuEventDestroy_v2(end)
            self.driver.cuMemFree_v2(buffer_a.value)
            self.driver.cuMemFree_v2(buffer_b.value)

    def diffusion_radius(self, h, w, steps, dt):
        return self.radius_by_shape.get((h, w, int(steps), float(dt)), self.radius)

    def device_buffer(self, name, nbytes):
        nbytes = max(8, int(nbytes))
        old = self.device_buffers.get(name)
        if old is not None and old[1] >= nbytes:
            return old[0]
        if old is not None:
            self._check(self.driver.cuMemFree_v2(old[0]))
        address = ct.c_uint64()
        self._check(self.driver.cuMemAlloc_v2(ct.byref(address), nbytes))
        self.device_buffers[name] = (address.value, nbytes)
        return address.value

    def host_buffer(self, name, nbytes):
        nbytes = max(8, int(nbytes))
        old = self.host_buffers.get(name)
        if old is not None and old[1] >= nbytes:
            return old[0]
        if old is not None:
            self._check(self.driver.cuMemFreeHost(ct.c_void_p(old[0])))
        address = ct.c_void_p()
        self._check(self.driver.cuMemHostAlloc(ct.byref(address), nbytes, 0))
        self.host_buffers[name] = (address.value, nbytes)
        return address.value

    def launch(self, name, grid, block, arguments, stream=None):
        values = list(arguments)
        pointers = [
            ct.cast(ct.pointer(value), ct.c_void_p) for value in values
        ]
        parameters = (ct.c_void_p * len(values))(*pointers)
        gx, gy, gz = grid
        bx, by, bz = block
        target_stream = self.stream if stream is None else stream
        self._check(self.driver.cuLaunchKernel(
            self.functions[name], gx, gy, gz, bx, by, bz, 0,
            target_stream, parameters, None,
        ))

    def output_array(self, shape):
        """Return a reusable pinned output and its address, or (None, 0).

        A block is reused only after the previously returned NumPy view has
        been released. This avoids an extra pinned-to-pageable copy without
        overwriting an output a caller still holds.
        """
        shape = tuple(int(value) for value in shape)
        count = math.prod(shape)
        nbytes = count * 8
        for block in self.output_blocks:
            if block["nbytes"] == nbytes and block["weak"]() is None:
                view = np.ctypeslib.as_array(block["buffer"])
                view.shape = shape
                block["weak"] = weakref.ref(view)
                return view, block["address"]
        if self.output_pool_bytes + nbytes <= self.output_pool_limit:
            address = ct.c_void_p()
            self._check(self.driver.cuMemHostAlloc(
                ct.byref(address), max(8, nbytes), 0
            ))
            ct.memset(address, 0, max(8, nbytes))
            buffer = (ct.c_double * count).from_address(address.value)
            view = np.ctypeslib.as_array(buffer)
            view.shape = shape
            self.output_blocks.append({
                "address": address.value,
                "nbytes": nbytes,
                "buffer": buffer,
                "weak": weakref.ref(view),
            })
            self.output_pool_bytes += nbytes
            return view, address.value
        return None, 0

    def copy_to_device(self, destination, array, stream=None):
        target_stream = self.stream if stream is None else stream
        self._check(self.driver.cuMemcpyHtoDAsync_v2(
            destination, ct.c_void_p(int(array.ctypes.data)),
            int(array.nbytes), target_stream,
        ))

    def copy_from_device(self, host_address, source, nbytes, stream=None):
        target_stream = self.stream if stream is None else stream
        self._check(self.driver.cuMemcpyDtoHAsync_v2(
            ct.c_void_p(host_address), source, int(nbytes), target_stream
        ))

    def synchronize(self, stream=None):
        target_stream = self.stream if stream is None else stream
        self._check(self.driver.cuStreamSynchronize(target_stream))

    def zero_device(self, destination, nbytes, stream=None):
        target_stream = self.stream if stream is None else stream
        self._check(self.driver.cuMemsetD8Async(
            destination, 0, int(nbytes), target_stream
        ))

    def record_inputs_ready(self):
        self._check(self.driver.cuEventRecord(self.inputs_ready, self.copy_stream))

    def wait_for_inputs(self):
        self._check(self.driver.cuStreamWaitEvent(self.stream, self.inputs_ready, 0))

    def replay_or_capture_diffusion(self, key, launch_sequence):
        cached = self.graph_cache.get(key)
        if cached is not None:
            self._check(self.driver.cuGraphLaunch(cached[0], self.stream))
            return cached[1]
        if len(self.graph_cache) >= 64:
            return launch_sequence()
        self._check(self.driver.cuStreamBeginCapture(self.stream, 0))
        final = launch_sequence()
        graph = ct.c_void_p()
        self._check(self.driver.cuStreamEndCapture(self.stream, ct.byref(graph)))
        executable = ct.c_void_p()
        self._check(self.driver.cuGraphInstantiateWithFlags(
            ct.byref(executable), graph, 0
        ))
        self.driver.cuGraphDestroy(graph)
        self.graph_cache[key] = (executable, final)
        self._check(self.driver.cuGraphLaunch(executable, self.stream))
        return final

    def gemm(self, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc):
        alpha_value = ct.c_double(alpha)
        beta_value = ct.c_double(beta)
        status = self.cublas.cublasDgemm_v2(
            self.blas_handle, trans_a, trans_b, m, n, k,
            ct.byref(alpha_value), ct.c_void_p(a), lda,
            ct.c_void_p(b), ldb, ct.byref(beta_value),
            ct.c_void_p(c), ldc,
        )
        if status != 0:
            raise RuntimeError(f"cuBLAS DGEMM failed with status {status}")


def _get_engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = _Engine()
    return _ENGINE


def _attention_error_bound(p, m):
    """Conservative estimate of changes caused by GEMM reassociation."""
    n, d = p.shape
    norms = np.einsum("ij,ij->i", p, p)
    largest = float(np.max(norms)) if norms.size else 0.0
    operations = float(d * d + 2 * d + 8)
    weights = operations - np.arange(d * d, dtype=np.float64)
    flat_m = np.ascontiguousarray(m).reshape(-1)
    weighted2 = float(np.dot(weights * flat_m, weights * flat_m))
    unit = 2.0 ** -53
    score_error = (
        2.0 * unit * largest * math.sqrt(weighted2 / max(d, 1))
        / (1.0 - unit * operations)
    )
    feature_error = math.sqrt(max(largest, 0.0)) * (
        score_error + unit * (4.0 * n + 2.0 * d + 32.0)
    )
    return feature_error


def _needs_ordered_attention(
    energies, coords, feature_error, n, width, steps, dt, negative_grid
):
    if feature_error <= 0.0 or n == 0:
        return False
    if steps == 0 or dt == 0.0:
        gain = 1.0
        decay_ratio = 1.0
    elif 0.0 <= dt <= 0.25:
        gain = (1.0 + 0.051 * dt) ** steps
        decay_ratio = ((1.0 - 0.75 * dt) / (1.0 - 0.875 * dt)) ** steps
    else:
        return True

    absolute_budget = 4.0e-7 / gain
    relative_budget = 4.0e-7 / (max(negative_grid, 0.05) * decay_ratio)
    energy = np.maximum(np.asarray(energies[:n], dtype=np.float64), 0.0)
    error = feature_error * (2.0 * np.sqrt(energy) + feature_error)
    excess = error - relative_budget * energy
    flagged = excess > 0.0
    if not np.any(flagged):
        return False
    excess_flagged = excess[flagged]
    if float(np.sum(excess_flagged)) <= absolute_budget:
        return False
    indices = np.flatnonzero(flagged)
    sites = coords[indices, 0] * width + coords[indices, 1]
    _, inverse = np.unique(sites, return_inverse=True)
    site_sums = np.bincount(inverse, weights=excess_flagged)
    return bool(np.any(site_sums > absolute_budget))


def _fast_attention(engine, buffers, n, d, tile_rows):
    root_d = math.sqrt(float(d))
    p = buffers["p"]
    m = buffers["m"]
    q = buffers["q"]
    scores = buffers["scores"]
    u = buffers["u"]
    energy = buffers["energy"]

    # Column-major views: Q^T = M^T P^T.
    engine.gemm(0, 0, d, n, d, 1.0, m, d, p, d, 0.0, q, d)
    offset = 0
    while offset < n:
        rows = min(tile_rows, n - offset)
        # Scores stored row-major: S = P_tile Q^T / sqrt(D).
        engine.gemm(
            1, 0, n, rows, d, 1.0 / root_d,
            p, d, q + offset * d * 8, d, 0.0, scores, n,
        )
        if n <= 1024:
            softmax_kernel = "softmax_rows_fast4"
            softmax_block = 256
        elif n <= 2048:
            softmax_kernel = "softmax_rows_fast4"
            softmax_block = 512
        elif n <= 4096:
            softmax_kernel = "softmax_rows_fast4"
            softmax_block = 1024
        else:
            softmax_kernel = "softmax_rows"
            softmax_block = 256
        engine.launch(
            softmax_kernel, (rows, 1, 1), (softmax_block, 1, 1),
            [ct.c_uint64(scores), ct.c_int(n)],
        )
        # U = S P, stored as U^T = P^T S^T.
        engine.gemm(
            0, 0, d, rows, n, 1.0,
            p, d, scores, n, 0.0, u + offset * d * 8, d,
        )
        offset += rows
    engine.launch(
        "energy_rows", ((n + 255) // 256, 1, 1), (256, 1, 1),
        [ct.c_uint64(u), ct.c_uint64(energy), ct.c_int(n), ct.c_int(d)],
    )


def _autotune_attention(engine, buffers, n, d, maximum_tile):
    """Choose a score-tile height that minimizes attention time on this GPU."""
    l2 = engine.l2_bytes if engine.l2_bytes > 0 else (6 << 20)
    candidates = {
        maximum_tile,
        max(1, maximum_tile // 2),
        max(1, maximum_tile // 4),
        max(1, maximum_tile // 8),
        max(1, (l2 // 2) // (8 * n)),
        max(1, (l2 // 4) // (8 * n)),
    }
    candidates = sorted({min(maximum_tile, value) for value in candidates if value >= 1})
    start = ct.c_void_p()
    end = ct.c_void_p()
    engine._check(engine.driver.cuEventCreate(ct.byref(start), 0))
    engine._check(engine.driver.cuEventCreate(ct.byref(end), 0))
    best_tile = maximum_tile
    best_time = float("inf")
    try:
        for tile in candidates:
            _fast_attention(engine, buffers, n, d, tile)
            samples = []
            for _ in range(3):
                engine._check(engine.driver.cuEventRecord(start, engine.stream))
                _fast_attention(engine, buffers, n, d, tile)
                engine._check(engine.driver.cuEventRecord(end, engine.stream))
                engine._check(engine.driver.cuEventSynchronize(end))
                elapsed = ct.c_float()
                engine._check(engine.driver.cuEventElapsedTime(
                    ct.byref(elapsed), start, end
                ))
                samples.append(float(elapsed.value))
            samples.sort()
            if samples[1] < best_time:
                best_time = samples[1]
                best_tile = tile
    finally:
        engine.driver.cuEventDestroy_v2(start)
        engine.driver.cuEventDestroy_v2(end)
    engine.tile_choices[(n, d)] = best_tile
    return best_tile


def _ordered_attention(engine, buffers, n, d, tile_rows):
    root_d = math.sqrt(float(d))
    p = buffers["p"]
    m = buffers["m"]
    scores = buffers["scores"]
    u = buffers["u"]
    energy = buffers["energy"]
    offset = 0
    while offset < n:
        rows = min(tile_rows, n - offset)
        pair_count = rows * n
        engine.launch(
            "ordered_scores", ((pair_count + 255) // 256, 1, 1), (256, 1, 1),
            [
                ct.c_uint64(scores), ct.c_uint64(p), ct.c_uint64(m),
                ct.c_int(n), ct.c_int(d), ct.c_double(root_d),
                ct.c_int(offset), ct.c_int(rows),
            ],
        )
        engine.launch(
            "ordered_softmax", (rows, 1, 1), (32, 1, 1),
            [ct.c_uint64(scores), ct.c_int(n)],
        )
        value_count = rows * d
        engine.launch(
            "ordered_values", ((value_count + 255) // 256, 1, 1), (256, 1, 1),
            [
                ct.c_uint64(scores), ct.c_uint64(p), ct.c_uint64(u),
                ct.c_int(n), ct.c_int(d), ct.c_int(offset), ct.c_int(rows),
            ],
        )
        offset += rows
    engine.launch(
        "energy_rows", ((n + 255) // 256, 1, 1), (256, 1, 1),
        [ct.c_uint64(u), ct.c_uint64(energy), ct.c_int(n), ct.c_int(d)],
    )


def _diffuse_sequence(engine, current, next_buffer, h, w, steps, dt):
    remaining = int(steps)
    radius = engine.diffusion_radius(h, w, steps, dt)
    block_grid = ((w + 31) // 32, (h + 31) // 32, 1)
    once_grid = ((w + 31) // 32, (h + 7) // 8, 1)
    while remaining >= radius:
        engine.launch(
            f"diffuse_r{radius}", block_grid, (32, 16, 1),
            [
                ct.c_uint64(current), ct.c_uint64(next_buffer),
                ct.c_int(h), ct.c_int(w), ct.c_double(dt),
            ],
        )
        current, next_buffer = next_buffer, current
        remaining -= radius
    while remaining > 0:
        engine.launch(
            "diffuse_once", once_grid, (32, 8, 1),
            [
                ct.c_uint64(current), ct.c_uint64(next_buffer),
                ct.c_int(h), ct.c_int(w), ct.c_double(dt),
            ],
        )
        current, next_buffer = next_buffer, current
        remaining -= 1
    return current


def _diffuse(engine, current, next_buffer, h, w, steps, dt):
    if steps <= 0 or dt == 0.0:
        return current
    key = (
        h, w, int(steps), dt, int(current), int(next_buffer),
        engine.diffusion_radius(h, w, steps, dt),
    )
    return engine.replay_or_capture_diffusion(
        key,
        lambda: _diffuse_sequence(
            engine, current, next_buffer, h, w, steps, dt
        ),
    )


def solve(P, M, grid, coords, steps, dt):
    p_host = np.ascontiguousarray(P, dtype=np.float64)
    m_host = np.ascontiguousarray(M, dtype=np.float64)
    grid_host_input = np.ascontiguousarray(grid, dtype=np.float64)
    coords_host = np.ascontiguousarray(coords, dtype=np.int64)
    n, d = p_host.shape
    h, w = grid_host_input.shape
    if m_host.shape != (d, d) or coords_host.shape != (n, 2):
        raise ValueError("Inconsistent LegacyFlow input shapes")
    if min(n, d, h, w) < 1:
        raise ValueError("LegacyFlow dimensions must be positive")
    steps = int(steps)
    dt = float(dt)

    engine = _get_engine()
    tile_rows = min(n, max(1, (1 << 27) // n))
    cell_count = h * w
    buffers = {
        "p": engine.device_buffer("p", n * d * 8),
        "m": engine.device_buffer("m", d * d * 8),
        "q": engine.device_buffer("q", n * d * 8),
        "scores": engine.device_buffer("scores", tile_rows * n * 8),
        "u": engine.device_buffer("u", n * d * 8),
        "energy": engine.device_buffer("energy", n * 8),
        "grid_a": engine.device_buffer("grid_a", cell_count * 8),
        "grid_b": engine.device_buffer("grid_b", cell_count * 8),
        "coords": engine.device_buffer("coords", n * 2 * 8),
        "negative": engine.device_buffer("negative", 8),
    }
    grid_bytes = cell_count * 8
    energy_bytes = n * 8
    engine.copy_to_device(buffers["p"], p_host)
    engine.copy_to_device(buffers["m"], m_host)
    energy_pinned = engine.host_buffer("energy_host", energy_bytes)

    feature_error = _attention_error_bound(p_host, m_host)
    force_ordered = (
        feature_error >= 5.0e-8
        or (dt != 0.0 and steps > 0 and not (0.0 <= dt <= 0.25))
    )
    if force_ordered:
        _ordered_attention(engine, buffers, n, d, tile_rows)
    else:
        choice_key = (n, d)
        if choice_key in engine.tile_choices:
            tile_rows = engine.tile_choices[choice_key]
        elif n >= 512 and (
            engine.major == 7
            or os.environ.get("LEGACYFLOW_FORCE_AUTOTUNE") == "1"
        ):
            tile_rows = _autotune_attention(engine, buffers, n, d, tile_rows)
        _fast_attention(engine, buffers, n, d, tile_rows)

    # Queue the large input copy only after attention kernels are enqueued.
    # The driver's pageable-to-staging copy then runs on the CPU while the GPU
    # is already executing attention.
    engine.copy_to_device(buffers["grid_a"], grid_host_input, engine.copy_stream)
    engine.copy_to_device(buffers["coords"], coords_host, engine.copy_stream)
    engine.zero_device(buffers["negative"], 8, engine.copy_stream)
    engine.launch(
        "grid_negative",
        (min(256, (cell_count + 255) // 256), 1, 1),
        (256, 1, 1),
        [
            ct.c_uint64(buffers["grid_a"]), ct.c_uint64(cell_count),
            ct.c_uint64(buffers["negative"]),
        ],
        engine.copy_stream,
    )
    negative_pinned = engine.host_buffer("negative_host", 8)
    engine.copy_from_device(
        negative_pinned, buffers["negative"], 8, engine.copy_stream
    )
    engine.record_inputs_ready()

    if not force_ordered:
        engine.copy_from_device(energy_pinned, buffers["energy"], energy_bytes)
        engine.synchronize()
        engine.synchronize(engine.copy_stream)
        energy_view = np.ctypeslib.as_array(
            (ct.c_double * n).from_address(energy_pinned)
        )
        negative_grid = float(np.ctypeslib.as_array(
            (ct.c_double * 1).from_address(negative_pinned)
        )[0])
        if _needs_ordered_attention(
            energy_view, coords_host, feature_error, n, w, steps, dt,
            negative_grid,
        ):
            _ordered_attention(engine, buffers, n, d, tile_rows)

    current = buffers["grid_a"]
    next_buffer = buffers["grid_b"]
    engine.wait_for_inputs()
    engine.launch(
        "deposit", ((n + 255) // 256, 1, 1), (256, 1, 1),
        [
            ct.c_uint64(current), ct.c_uint64(buffers["coords"]),
            ct.c_uint64(buffers["energy"]), ct.c_int(n), ct.c_int(w),
        ],
    )
    current = _diffuse(engine, current, next_buffer, h, w, steps, dt)

    final_grid, grid_destination = engine.output_array((h, w))
    energy, energy_destination = engine.output_array((n,))
    if final_grid is None:
        grid_destination = engine.host_buffer("grid_host", grid_bytes)
    if energy is None:
        energy_destination = energy_pinned
    engine.copy_from_device(grid_destination, current, grid_bytes)
    engine.copy_from_device(energy_destination, buffers["energy"], energy_bytes)
    engine.synchronize()

    if final_grid is None:
        final_grid = np.empty((h, w), dtype=np.float64)
        ct.memmove(int(final_grid.ctypes.data), grid_destination, grid_bytes)
    if energy is None:
        energy = np.empty(n, dtype=np.float64)
        ct.memmove(int(energy.ctypes.data), energy_destination, energy_bytes)
    return final_grid, energy


_ENGINE = _Engine()
