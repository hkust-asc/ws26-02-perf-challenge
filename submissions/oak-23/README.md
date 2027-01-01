# oak-23 — LegacyFlow

- **Stack:** `python/3.12-sci` + `cuda/12.4` (C++17 / AVX2 host + CUDA `sm_70` / cuBLAS for Tesla V100)
- **Approach:**
  - **Stage 1 (Particle Energy / Attention):**
    - Closed-form $M = 0$ AVX2 host fast path for zero-interaction inputs.
    - For $N \ge 4096, D \le 64$: device-gated 2-CTA/SM exact-FP64 FlashAttention (`BM=32, BN=32` for $33 \le D \le 64$, 0 register spills, zero host synchronization) overlapped with 2-chunk pinned `P` H2D transfers.
    - For $D > 64$ or smaller $N$: 30-bit 6-slot dyadic fixed-point Ozaki Tensor Core GEMM (`cublasGemmEx` `FP16`/`FP32`) with streamed-`P` Expanding-L score overlap, zero-stack-frame 2-plane Split-U softmax, unchunked correction tail GEMMs, sparse exact-FP64 top-entry accumulation with per-row Cauchy–Schwarz certification, and 2-stage all-80-SM device-driven FP64 recompute for uncertified rows, plus a deterministic exact-FP64 fallback (`Engine 2`).
  - **Stage 2 (Grid Deposit & Cancellation Audit):**
    - Unified GPU cell-occupancy and scatter hash table handling arbitrary duplicate/hotspot coordinates in parallel.
    - Zero-host-sync GPU Stage-2 negative-grid cancellation audit that detects catastrophic cancellation and recomputes flagged rows on-device in exact FP64 (`<= 512` rows) or via full exact-FP64 fallback.
  - **Stage 3 (Periodic 5-Point Stencil & PCIe Overlap):**
    - Compile-time unrolled 80-row FP32 Horner temporal-blocked (`K <= 8`) stencil kernels with dynamic range tracking and automatic exact-FP64 fallback when value range, `dt`, or accuracy bounds require FP64.
    - Decoupled pure-DMA `int24` H2D and piecewise log-like `c20` (+ sparse FP64 overflow) D2H AVX2 codecs overlapped with GPU compute across five CUDA streams using B-panel and 2-piece zero-redundancy time-skewed schedules.
    - 6-slot best-fit refcount-safe (`sys.getrefcount == 2`) aligned output buffer pool in `solution.py` to avoid repeated host page faults while preserving input immutability and output safety.
- **Public results (`v100_pcie` and `v100_sxm2`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all 4/4 PASS (`max_abs <= 2.56e-05`, `max_rel <= 2.58e-03`; builds cleanly with 0 warnings and 0 register spills).
  - `public_bench` median wall time: **`1.08–1.10 ms`** (`1.02 ms` min) on `v100_pcie` (`PCIe Gen3 x16`), **`1.39 ms`** via `run_slurm.sh` on `v100_pcie` (`PCIe Gen3 x4`), and **`1.13–1.15 ms`** on `v100_sxm2` (`PCIe Gen3 x8`).
- **Notes / AI usage:**
  - Developed and verified with AI coding assistance for kernel architecture, V100 profiling, and verification scripting.
  - Verified against the official counterexample harness (`make_hack_example.py` -> `eval.py --verify-hack` returns `[HACK DEFENDED]`) and a 51-case adversarial correctness suite covering `steps=0`, duplicate hotspot coordinates, negative-grid Stage-2 cancellation (`steps=0` and `steps=10`), $M=0$, non-negative $P, M \ge 0$, odd/prime grid and feature shapes, non-contiguous inputs, codec boundary/mid-panel overflow, input immutability, output buffer aliasing, and multi-threaded concurrent calls.

## Files

| File | Role |
|---|---|
| `README.md` | Submission overview, approach summary, and public V100 results. |
| `modules.txt` | Cluster Lmod modules (`python/3.12-sci`, `cuda/12.4`). |
| `solution.py` | Thin `ctypes` wrapper, 6-slot best-fit refcount-safe aligned output buffer pool, contiguity/immutability guards, and thread lock. |
| `build.sh` | Builds `_osoo_flow.so` (`g++ -O3 -march=native` + `nvcc -O3 -arch=sm_70 -lcublas` with embedded CUDA RPATH). |
| `osoo_codec.h` | Shared fixed-point `int24` H2D and piecewise log-like `c20` D2H codec constants (`[-2, 2]`). |
| `osoo_flow.h` | C/C++ ABI boundary between the host codec/D2H ring (`osoo_host.cpp`) and CUDA engine (`osoo_cuda.cu`). |
| `osoo_host.cpp` | AVX2 vectorized `f64 <-> int24 / f32 / c20` codecs, closed-form $M = 0$ AVX2 fast path, and per-slot lock-free D2H decode ring. |
| `osoo_attention.cuh` | 30-bit 6-slot dyadic Ozaki Tensor Core prep, 2-plane Split-U softmax, sparse exact-FP64 top-entry accumulator with Cauchy–Schwarz certification, 2-stage all-80-SM device-driven FP64 recompute, 2-CTA/SM `D <= 64` FP64 FlashAttention, and exact-FP64 Engine 2 kernels. |
| `osoo_stencil.cuh` | Unified GPU cell-occupancy & scatter hash table, zero-host-sync GPU Stage-2 negative-grid cancellation audit & row collection, compile-time unrolled 80-row FP32 Horner temporal-blocked (`K <= 8`) stencil kernels, and exact-FP64 stencil fallback. |
| `osoo_cuda.cu` | Five-stream async pipeline, streamed-`P` Expanding-L score overlap, 2-chunk pinned `P` H2D for FlashAttention, on-device Stage-2 cancellation recompute, pure-DMA decoupled `int24` H2D, B-panel & 2-piece time-skewed diffusion schedulers, and exact-FP64 fallbacks. |
