# Tyrcnex — LegacyFlow

- **Stack:** `python/3.12-sci` + `cuda/12.4` (C++17 / CUDA `sm_70` / OpenMP / AVX2 + CPython/NumPy C-API extension)
- **Approach:**
  - **Stage 1 (Attention):**
    - **Native Volta PTX `mma.sync.aligned.m8n8k4` 3-Slice Integer Ozaki-11 Fused FlashAttention (`D <= 96`, `N >= 1536`):** Eliminates `N × N` HBM score/weight materialization via exact power-of-two per-row scaling (`S = 1024`, radix `2^11`), mid-tile `K = 32` FP64 hi-folding (0.0 FP32 accumulation error), 0-bank-conflict XOR smem swizzle, 0 bytes register spill, reverse-half PV reuse of `P`, and 2-chunk fused Expanding-L streamed-`P` overlap for `N >= 5632`.
    - **Folded `K = 6·D_pad` 3-Slice Ozaki + Streaming Split-U (`D > 96`, `N^2·D > 1.5e8`):** Single folded FP16 Tensor Core score GEMM (`d_S`) with exact dyadic `S_max`, single-pass dynamic-smem streaming softmax (`ozaki_splitsm_stream_kernel`), chunked compensated tail GEMMs, coalesced 16-lane FP64 exact top dots, and Expanding-L streamed-`P`.
    - **Optimistic Per-Row INT31 `P` H2D (`4 B/elem`) + Exact Deterministic Guards:** Halves PCIe `P` H2D volume with exact spectral-norm Gram bounds (`host_m_norm_gram_ub`), per-row + H6 multi-particle cell-budget audits (`audit_cell_budget`, `mass_bad`, `top_trunc`), and lazy exact-FP64 recomputation (`recompute_rows_exact_fp64` / `run_flag_recompute_cublas`) on any violating row or cell.
  - **Stage 2 (Scatter-Add):** Warp-aggregated (`__match_any_sync`) + shared-memory open-addressing FP64 hash table (`scatter_add_to_ht_kernel`) for hotspot immunity.
  - **Stage 3 (Periodic 5-Point Stencil & PCIe Transport):**
    - **1-Warp-Per-Row `float4` Shuffle Temporal-Blocked Stencil (`K = 8/6/4/2/1`, `blockDim = (32, 12)`, 2 CTAs/SM):** Exact-`a0` minimax rational `[5/4]` reaction approximation (`rcp.approx.ftz.f32` running concurrently on Volta SFU), zero horizontal `LDS` (register + warp shuffle), `float4` interior loads/stores, Discrete Maximum Principle branchless fast path, and a 64-entry CUDA Graph cache for multi-super-step chains.
    - **Zero-Redundancy Full-Duplex Time-Skewed Panels (`skew_plan = 4`)** with adaptive high-`steps/H` and large-`N` hotspot routing, vectorized `uint32`/`__byte_perm` `int24` H2D unpack, `float4` + warp-ballot `c20` D2H pack, and persistent multithreaded AVX2 `CodecPool` host codecs.
    - **Zero-Overhead CPython/NumPy C-API Wrapper (`pywrap.cpp`):** Fast contiguous-array checks, GIL release around thread-safe `lf_solve`, and import-time pre-faulted 64B-aligned refcount-safe 4-slot output pool eliminating cold Trial 1–2 page faults.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke` `(16,8,16,16,3)`: PASS (`4.94 ms`, `max_abs=4.52e-06`, `max_rel=9.65e-07`)
  - `public_small` `(128,24,96,96,6)`: PASS (`2.09 ms`, `max_abs=3.76e-06`, `max_rel=1.11e-04`)
  - `public_medium` `(256,32,128,128,10)`: PASS (`0.35 ms`, `max_abs=2.56e-05`, `max_rel=1.36e-03`)
  - `public_bench` `(1024,64,512,512,20)`: PASS (`2.12 ms`, `max_abs=1.04e-05`, `max_rel=1.54e-03`)
  - `public_bench` steady-state median wall time: **1.12 ms** (trials: `1.12, 1.14, 1.13, 1.11, 1.11 ms`)
- **Notes / AI usage:** AI coding tools were used to assist with Volta PTX kernel design, optimization sweeps, and adversarial testing. Verified against `eval.py --suite public --trials 5` (4/4 PASS), 13/13 adversarial hack cases (`steps=0`, `dt=0`, duplicate/hotspot coordinates, `S_cancel`, `U_cancel`, non-contiguous inputs, prime dimensions, `max_abs=1e3`, `2x2` grid, skewed `P`, zero mutation), 31/31 large-`N` normal + adversarial exact PyTorch FP64 checks (`max g_tol=0.7881`, `max e_tol=0.2684`), and pool/threading/bit-identity (`144/144`) tests.
