# wylited — LegacyFlow

- **Stack:** `python/3.12-sci` + `cuda/12.4` (C++17/CUDA `sm_70`, OpenMP + AVX2 host code)
- **Approach:**
  - **Attention (Engine 1):** stacked-K 3-slice Ozaki split on `P`/`Q = P @ M / sqrt(D)` feeding `cublasGemmEx` Tensor Core FP16 inputs with FP32 accumulation for the high-order score terms, plus a split-U path: FP32 softmax tail weights in FP16 for a fast Tensor Core `U` product, while the top weights are accumulated sparsely in FP32. Runtime error-bound checks route unsafe inputs to an exact FP64 engine.
  - **Scatter / grid stencil:** CUDA hash-table scatter-add into FP32, temporal-blocked shared-memory stencil with a drift-free FP32 update, and runtime guards that fall back to FP64 for large/ill-conditioned grids.
  - **Transfers / CPU:** per-row int32 packing for `P` (AVX2 host scan), int24 grid compression for H2D/D2H, pinned double-buffered chunks, and OpenMP-thread-capped conversions.
- **Public results** (`python/3.12-sci` + `cuda/12.4`, V100-PCIE-32GB):
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS
    - max abs/rel: `4.52e-06 / 8.67e-07`, `3.76e-06 / 1.68e-04`, `2.56e-05 / 7.76e-04`, `1.04e-05 / 2.08e-03`
  - `public_bench` median wall time: `1.30 ms`
  - `eval.py --verify-hack`: `[HACK DEFENDED]` (exit 1, `max_abs=2.91e-11`, `max_rel=6.66e-15`)
- **Local proxy checks (`vB`, V100-PCIE-32GB, PyTorch FP64 reference):**
  - median total: `35.78 ms` (`bench_attn=12.41`, `bench_stencil=15.53`, `bench_hotspot=7.79 ms`)
  - `vC` / `vA` / `vE` accuracy sweep and 12 adversarial cases all passed (worst tolerance ratios `g_tol=0.64`, `e_tol=0.17`).
- **Notes / AI usage:** Built and refined with AI coding assistance; verified on the cluster with public, hack, and proxy suites. Edge cases checked: `steps=0`, duplicate coordinates/hotspots, odd dimensions, `D=256`, high-magnitude FP64 fallback, non-contiguous inputs.
