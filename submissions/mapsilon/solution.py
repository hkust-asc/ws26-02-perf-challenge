"""LegacyFlow: PyTorch and my own CUDA kernels (kernel.cu), all in 64-bit numbers.

Attention: PyTorch in pieces. My fused kernel is included, but was slower on the V100.
Scatter:   index_add_, which adds atomically.
Stencil:   a kernel with up to four time steps per launch, in shared memory.
If the kernels cannot be compiled, everything runs in plain PyTorch with the same results.
"""
import ctypes
import ctypes.util
import glob
import math
import sys
from pathlib import Path

import numpy as np
import torch


class Kernels:
    """Compiles CUDA source code and launches its kernels on PyTorch's current stream."""

    def __init__(self, source, name="kernel.cu"):
        torch.zeros(1, device="cuda")                        # PyTorch starts CUDA; we use the same connection
        self.driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        self.driver.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        self.code = self.compile(source, name)               # keep it: the driver may read it later
        self.module, self.found = ctypes.c_void_p(), {}
        self.ok(self.driver.cuModuleLoadData(ctypes.byref(self.module), self.code), "loading the kernels")

    @staticmethod
    def ok(code, what):
        if code != 0:
            raise RuntimeError(f"{what} failed with CUDA error {code}")

    @staticmethod
    def compiler():
        """NVRTC, the CUDA compiler as a library. PyTorch brings it along."""
        lib = Path(torch.__file__).parent / "lib"
        if sys.platform == "win32":
            names, load = sorted(glob.glob(str(lib / "nvrtc64_*_0.dll"))), ctypes.WinDLL
        else:
            folders = [lib] + [Path(p) / "nvidia" / "cuda_nvrtc" / "lib" for p in sys.path if p]
            names = ["libnvrtc.so.12", "libnvrtc.so"] + [f for d in folders for f in sorted(glob.glob(str(d / "libnvrtc.so*")))]
            names, load = names + [x for x in [ctypes.util.find_library("nvrtc")] if x], ctypes.CDLL
        for n in names:
            if "builtins" not in n and ".alt." not in n:
                try:
                    return load(n)
                except OSError:
                    pass
        raise OSError("the CUDA compiler library (NVRTC) was not found")

    def compile(self, source, name):
        rtc, program, size = self.compiler(), ctypes.c_void_p(), ctypes.c_size_t()
        self.ok(rtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), name.encode(), 0, None, None), "starting the compiler")
        major, minor = torch.cuda.get_device_capability()
        options = [f"-arch=sm_{major}{minor}".encode(), b"-std=c++17"]
        if rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options)) != 0:
            rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError("the compiler found a mistake:\n" + log.value.decode(errors="replace"))
        self.ok(rtc.nvrtcGetCUBINSize(program, ctypes.byref(size)), "compiling")
        code = ctypes.create_string_buffer(size.value)
        self.ok(rtc.nvrtcGetCUBIN(program, code), "compiling")
        rtc.nvrtcDestroyProgram(ctypes.byref(program))
        return code

    def launch(self, name, blocks, threads, args, shared=0):
        """Run the kernel `name` with `blocks` blocks of `threads` threads each.

        blocks, threads: one number, or (x, y).   shared: bytes of shared memory per block.
        args: a tensor becomes a pointer to its data, a Python int an `int`, a float a `double`.
        """
        three = lambda v: (tuple(v) + (1, 1))[:3] if isinstance(v, (tuple, list)) else (v, 1, 1)
        if name not in self.found:
            f = ctypes.c_void_p()
            self.ok(self.driver.cuModuleGetFunction(ctypes.byref(f), self.module, name.encode()), f"finding the kernel {name}")
            self.found[name] = f
        f = self.found[name]
        if shared > 48 * 1024:                               # more than 48 KB must be asked for
            self.ok(self.driver.cuFuncSetAttribute(f, 8, shared), "asking for shared memory")
        values = [ctypes.c_uint64(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_double(a) if isinstance(a, float)
                  else ctypes.c_int(a) for a in args]
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in values])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.ok(self.driver.cuLaunchKernel(f, *three(blocks), *three(threads), shared, stream, pointers, None), f"launching {name}")


def load_kernels():
    """Compile kernel.cu, which lies next to this file. Without it, everything still works in plain PyTorch."""
    try:
        return Kernels(Path(__file__).with_name("kernel.cu").read_text(encoding="utf-8"))
    except Exception as problem:
        print(f"[solution] no kernels, using PyTorch: {problem}", file=sys.stderr)
        return None


KERNELS = load_kernels()


KERNEL_FROM = 10**9  # measured on the V100: PyTorch attention is faster at every size tested (up to 16384)


def softmax_rows(S):
    S = S - S.amax(dim=1, keepdim=True)
    S = torch.exp(S)
    return S / S.sum(dim=1, keepdim=True)


def scatter_add(g, coords, energy):
    W = g.shape[1]
    cell = coords[:, 0] * W + coords[:, 1]
    g.view(-1).index_add_(0, cell, energy)


def stencil_torch(g, steps, dt):
    for _ in range(steps):
        lap = g.roll(1, 0) + g.roll(-1, 0) + g.roll(1, 1) + g.roll(-1, 1) - 4.0 * g
        g = g + dt * (0.2 * lap - 0.1 * torch.tanh(g) + 0.05 * torch.sin(g))
    return g


def energy_chunked(P, M, chunk_bytes=256 * 2**20):
    N, D = P.shape
    Q = P @ M / math.sqrt(D)
    rows = max(1, chunk_bytes // (8 * N))
    energy = torch.empty(N, dtype=P.dtype, device=P.device)
    for start in range(0, N, rows):
        A = softmax_rows(Q[start:start + rows] @ P.T)
        U = A @ P
        energy[start:start + rows] = (U * U).sum(dim=1)
    return energy


def stencil_kernel(g, steps, dt):
    """Stage 3 with up to four time steps per launch. Uses g as working space and returns the result."""
    H, W = g.shape
    src, dst = g, torch.empty_like(g)

    # (blocks in x, blocks in y). A block owns 56 x 24 cells.
    # Add your code here.
    blocks = ((W + 55) // 56, (H + 23) // 24)

    for done in range(0, steps, 4):
        # How many steps in this launch?
        # Add your code here.
        now = min(4, steps - done)
        KERNELS.launch("tile", blocks, (32, 8), [src, dst, H, W, now, dt])
        src, dst = dst, src
    return src


def energy_kernel(P, M):
    """Stage 1 with the fused kernel. Works for up to 128 features.

    Args:
        P: The features, a float64 tensor on the graphics card, shape (N, D).
        M: The interaction matrix, shape (D, D).

    Returns:
        The energies, shape (N,).
    """
    N, D = P.shape
    width = next(w for w in (16, 32, 48, 64, 96, 128) if w >= D)          # the smallest that is wide enough
    Q = torch.zeros(N, width, dtype=torch.float64, device="cuda")
    K = torch.zeros(N, width, dtype=torch.float64, device="cuda")
    K[:, :D] = P

    # The first D columns of Q; the others stay 0.
    # Add your code here.
    Q[:, :D] = P @ M / math.sqrt(D)

    # The number of blocks, and the bytes of shared memory per block.
    # Add your code here.
    blocks = (N + 31) // 32
    shared = 8 * (32 * width + 32 * width + 32 * 32)  # bytes for rows, keys, weights

    energy = torch.empty(N, dtype=torch.float64, device="cuda")
    KERNELS.launch(f"attention_{width}", blocks, (16, 16), [Q, K, energy, N], shared=shared)
    return energy


def run_energy(P, M):
    """Stage 1 with the method that is faster for this size, or PyTorch if there are no kernels."""
    N, D = P.shape
    # Add your code here.
    if KERNELS is not None and N >= KERNEL_FROM and D <= 128:
        return energy_kernel(P, M)
    return energy_chunked(P, M)


def run_stencil(g, steps, dt):
    """Stage 3 with the kernel, or PyTorch if there are no kernels."""
    if KERNELS is not None:
        return stencil_kernel(g, steps, dt)
    return stencil_torch(g, steps, dt)


def solve(P, M, grid, coords, steps, dt):
    """The whole simulation. NumPy arrays go in, two NumPy arrays (final grid, energy) come out."""
    P, M, grid = (torch.from_numpy(np.ascontiguousarray(v, dtype=np.float64)).to("cuda") for v in (P, M, grid))
    coords = torch.from_numpy(np.ascontiguousarray(coords, dtype=np.int64)).to("cuda")

    # Attention, scatter, stencil.
    # Add your code here.
    energy = run_energy(P, M)
    scatter_add(grid, coords, energy)
    grid = run_stencil(grid, int(steps), float(dt))
    return grid.cpu().numpy(), energy.cpu().numpy()
