# nooobkevin — Operation LegacyFlow (`v155`)

Single-GPU Volta (`sm_70`, Tesla V100 PCIe 32 GB) solver for Operation LegacyFlow.

## Key Optimizations

- **Tensor-Core Flash Attention + Exact FP64 Refinement (`v150_engine.cuh`)**: Split-FP16 `mma.sync.aligned.m8n8k4` FlashAttention-2 with bank-conflict-free XOR swizzles (`D=96, 128`), `LDS.128` loads, compact `Q_lo_v4` layout, fused presampling, and candidate refinement in FP64.
- **Temporal-Blocked Reverse-Band Stencil**: 8-step shared-memory/register temporal blocking in FP32 with a rational `deg-4/4` fast path (`|u| <= 2.0`), Cody-Waite range reduction for `|u| <= 1e6`, warp-local slow bypass on `hotspot`, and CUDA Graph replay across reverse-ordered overlapping bands (`nb=4` on `2048x2048 S=160`, `nb=3` on `1511x1523 S=80`). Small grids (`512x512 S=10`) use a captured 5-step native FP64 temporal kernel with a degree-11 Chebyshev polynomial.
- **24-bit Fixed-Point Grid H2D Packing (`host_cast.cpp`)**: AVX2 spin-pool packer compresses bounded grids (`|grid| < 2.0`) to signed 24-bit fixed-point (3 bytes/cell, 25% less PCIe H2D traffic) with inline range/NaN/Inf detection and GPU unpacking (`unpack_i24_to_f32_band`).
- **Low-Overhead Runtime (`pywrap.cpp`, `solution.py`)**: CPython C-API entry point backed by a pre-touched pinned output pool (512 MiB cap, LRU reuse), `cudaDeviceScheduleSpin`, `mallopt`, and overlapped upload/compute/download CUDA streams.
- **Full Accuracy & Adversarial Fallbacks**: Inputs outside fast-path bounds (`|grid| >= 2.0` on pack24, `|u| > 1e6`, non-contiguous arrays, `steps == 0`, extreme aspect ratios, or attention gate failures) fall back cleanly to the FP64-safe path.

## Verified Results (`slurm-cn01`, V100 PCIe x16, 4 vCPU, `1230 MHz`)

- `solrace.py v155-sub15 3` (clean): **14.841 ms** median (`[14.684, 14.841, 14.898]`), all 9 trials `< 15.00 ms`, max error fraction `0.4674`.
- `PUBLIC_CASES`, `HIDDEN_ADVERSARIAL_CASES`, `edge86`, 18 randomized `verification.py` cases, pack24/`>1e6` fallbacks, non-contiguous inputs, and retained views: **all PASS**.
- Zero register spills across all compiled kernels (`-Xptxas -v`).
