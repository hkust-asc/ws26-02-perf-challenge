"""
Operation LegacyFlow — Attempt 2.

Precision-safe S1 policy:
  FP64: inputs, Q, S, rowmax/subtract/sum/normalize, A, U, energy, grid state/scatter, lap/update
  FP32: exp (after FP64 rowmax subtraction), stencil tanh/sin (sin range-reduced in FP64)
Performance:
  cuBLAS FP64 GEMMs for attention; custom CUDA temporal-blocked shared-memory stencil
  (4 steps per launch) and fused scatter (double atomicAdd). Pure-PyTorch fallback for
  CPU / missing native library.
"""

import ctypes
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROFILE = os.environ.get("LEGACYFLOW_PROFILE", "0") == "1"
LAST_PROFILE = None


class _EventProfiler:
    """Async CUDA-event stage profiler: records events without synchronizing between stages."""

    def __init__(self):
        self.events = []
        self.last_name = None

    def mark(self, name):
        if not PROFILE:
            return
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self.events.append((name, ev))

    def finish(self, total_wall_ms):
        global LAST_PROFILE
        if not PROFILE:
            LAST_PROFILE = None
            return
        torch.cuda.synchronize()
        rows = []
        for i in range(1, len(self.events)):
            name = self.events[i][0]
            prev_ev = self.events[i - 1][1]
            cur_ev = self.events[i][1]
            rows.append((name, prev_ev.elapsed_time(cur_ev)))
        LAST_PROFILE = {"total_ms": total_wall_ms, "rows": rows}
        print(f"\n[profile2] total_wall_ms={total_wall_ms:.3f}", file=sys.stderr)
        print(f"[profile2] {'stage':<18} {'ms':>9} {'pct':>7}", file=sys.stderr)
        for name, ms in rows:
            pct = 100.0 * ms / total_wall_ms if total_wall_ms > 0 else 0.0
            print(f"[profile2] {name:<18} {ms:>9.3f} {pct:>6.1f}%", file=sys.stderr)
        print(file=sys.stderr)


_LIB = None
_LIB_ERROR = None
_TRANSFER_STREAM = None


def _get_transfer_stream():
    global _TRANSFER_STREAM
    if _TRANSFER_STREAM is None:
        _TRANSFER_STREAM = torch.cuda.Stream()
    return _TRANSFER_STREAM
if torch.cuda.is_available():
    _lib_path = Path(__file__).resolve().parent / "liblegacyflow_kernels.so"
    if _lib_path.exists():
        try:
            _LIB = ctypes.CDLL(str(_lib_path))
            _LIB.lf_launch_scatter.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_longlong, ctypes.c_longlong, ctypes.c_void_p,
            ]
            _LIB.lf_launch_softmax.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
            ]
            _LIB.lf_launch_energy.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            _LIB.lf_launch_stencil_loop.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_double, ctypes.c_void_p,
            ]
            _LIB.lf_launch_stencil_loop.restype = ctypes.c_int
            _LIB.lf_poll_error.argtypes = []
            _LIB.lf_poll_error.restype = ctypes.c_int
            _LIB.lf_error_string.argtypes = [ctypes.c_int]
            _LIB.lf_error_string.restype = ctypes.c_char_p
        except Exception as exc:  # pragma: no cover - fallback path
            _LIB = None
            _LIB_ERROR = repr(exc)


def _check_cuda_error():
    if _LIB is None:
        return
    err = int(_LIB.lf_poll_error())
    if err != 0:
        msg = _LIB.lf_error_string(err)
        raise RuntimeError(f"CUDA kernel error {err}: {msg.decode() if msg else ''}")


def _torch_fallback(P, M, grid, coords, steps, dt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    P_t = torch.as_tensor(np.ascontiguousarray(P, dtype=np.float64), device=device)
    M_t = torch.as_tensor(np.ascontiguousarray(M, dtype=np.float64), device=device)
    grid_t = torch.as_tensor(np.ascontiguousarray(grid, dtype=np.float64), device=device).clone()
    coords_t = torch.as_tensor(np.ascontiguousarray(coords, dtype=np.int64), device=device)

    N, D = P_t.shape
    H, W = grid_t.shape

    Q = P_t @ M_t
    Q.mul_(1.0 / math.sqrt(float(D)))
    S = Q @ P_t.transpose(0, 1)
    rowmax = S.max(dim=1, keepdim=True).values
    S.sub_(rowmax)
    E32 = torch.exp(S.to(torch.float32))
    A = E32.to(torch.float64)
    A.div_(A.sum(dim=1, keepdim=True))
    U = A @ P_t
    energy_t = (U * U).sum(dim=1)

    flat_idx = coords_t[:, 0] * W + coords_t[:, 1]
    grid_flat = grid_t.reshape(-1).clone()
    grid_flat.index_add_(0, flat_idx, energy_t)
    cur = grid_flat.reshape(H, W)

    if steps > 0 and dt != 0.0:
        dt_f = float(dt)
        for _ in range(int(steps)):
            up = torch.roll(cur, shifts=1, dims=0)
            down = torch.roll(cur, shifts=-1, dims=0)
            left = torch.roll(cur, shifts=1, dims=1)
            right = torch.roll(cur, shifts=-1, dims=1)
            lap = up + down + left + right - 4.0 * cur
            rhs = 0.2 * lap - 0.1 * torch.tanh(cur) + 0.05 * torch.sin(cur)
            cur = cur + dt_f * rhs

    final_grid = cur.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
    energy = energy_t.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
    return final_grid, energy


def solve(P, M, grid, coords, steps, dt):
    if not torch.cuda.is_available() or _LIB is None:
        return _torch_fallback(P, M, grid, coords, steps, dt)

    import time
    t0 = time.perf_counter()
    prof = _EventProfiler()
    device = torch.device("cuda")
    N, D = int(P.shape[0]), int(P.shape[1])
    H, W = int(grid.shape[0]), int(grid.shape[1])

    prof.mark("start")
    # Allocate grid/coords device buffers BEFORE attention allocates/frees temporaries
    # (notably U), so the caching allocator cannot recycle U's block for cur while
    # attention kernels are still using it on the default stream.
    cur = torch.empty((H, W), dtype=torch.float64, device=device)
    coords_t = torch.empty((N, 2), dtype=torch.int64, device=device)
    start_ready = torch.cuda.Event()
    start_ready.record()
    P_t = torch.as_tensor(np.ascontiguousarray(P, dtype=np.float64), device=device)
    M_t = torch.as_tensor(np.ascontiguousarray(M, dtype=np.float64), device=device)
    prof.mark("h2d_PM")
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    # Attention: FP64 GEMMs, in-place fused softmax (FP64 math + FP32 exp).
    Q = P_t @ M_t
    Q.mul_(1.0 / math.sqrt(float(D)))
    S = Q @ P_t.transpose(0, 1)
    prof.mark("q_s_gemm")

    _LIB.lf_launch_softmax(ctypes.c_void_p(S.data_ptr()), ctypes.c_int(N), stream_ptr)
    prof.mark("softmax")

    A = S
    U = A @ P_t
    energy_t = torch.empty((N,), dtype=torch.float64, device=device)
    _LIB.lf_launch_energy(
        ctypes.c_void_p(U.data_ptr()),
        ctypes.c_void_p(energy_t.data_ptr()),
        ctypes.c_int(N),
        ctypes.c_int(D),
        stream_ptr,
    )
    del A, U
    prof.mark("u_energy")
    _check_cuda_error()

    # Energy D2H to pinned host memory (asynchronous on default stream).
    out_energy = torch.empty((N,), dtype=torch.float64, pin_memory=True)
    out_energy.copy_(energy_t, non_blocking=True)

    # Load grid/coords on a second stream; overlaps the attention kernels above.
    grid_np = np.ascontiguousarray(grid, dtype=np.float64)
    coords_np = np.ascontiguousarray(coords, dtype=np.int64)
    grid_cpu_t = torch.from_numpy(grid_np)
    coords_cpu_t = torch.from_numpy(coords_np)
    tstream = _get_transfer_stream()
    grid_ready = torch.cuda.Event()
    with torch.cuda.stream(tstream):
        tstream.wait_event(start_ready)
        cur.copy_(grid_cpu_t, non_blocking=True)
        coords_t.copy_(coords_cpu_t, non_blocking=True)
        grid_ready.record()
    torch.cuda.current_stream().wait_event(grid_ready)
    prof.mark("wait_grid_coords")

    # Fused scatter into the FP64 grid buffer.
    _LIB.lf_launch_scatter(
        ctypes.c_void_p(cur.data_ptr()),
        ctypes.c_void_p(energy_t.data_ptr()),
        ctypes.c_void_p(coords_t.data_ptr()),
        ctypes.c_longlong(N),
        ctypes.c_longlong(W),
        stream_ptr,
    )
    prof.mark("scatter")

    # Fused periodic stencil loop (temporal-blocked shared-memory kernel).
    if steps > 0 and dt != 0.0:
        nxt = torch.empty_like(cur)
        final_parity = _LIB.lf_launch_stencil_loop(
            ctypes.c_void_p(cur.data_ptr()),
            ctypes.c_void_p(nxt.data_ptr()),
            ctypes.c_int(H),
            ctypes.c_int(W),
            ctypes.c_int(int(steps)),
            ctypes.c_double(float(dt)),
            stream_ptr,
        )
        _check_cuda_error()
        final_t = nxt if (int(final_parity) == 1) else cur
    else:
        _check_cuda_error()
        final_t = cur
    prof.mark("stencil")

    out_grid = torch.empty((H, W), dtype=torch.float64, pin_memory=True)
    out_grid.copy_(final_t, non_blocking=True)
    torch.cuda.synchronize()
    final_grid = out_grid.numpy()
    energy = out_energy.numpy()
    prof.mark("d2h")
    total_ms = (time.perf_counter() - t0) * 1000.0
    prof.finish(total_ms)
    return final_grid, energy
