# xia770310-a11y — LegacyFlow

- **Stack:** `python/3.12-sci`, `gcc/13`, `cuda/12.4`
- **Approach:**
  - **Phase 1 (Metric Attention):** Replaced nested Python loops and dictionary caching with vectorized FP64 BLAS matrix multiplications (`(P @ M) @ P.T / sqrt(D)`), numerically stable in-place softmax, and matrix-vector energy norm accumulation.
  - **Phase 2 (Scatter-Add):** Replaced sequential coordinate updates with a CUDA kernel using 64-bit `atomicAdd` (`sm_70`) so duplicate particle coordinates accumulate accurately in parallel.
  - **Phase 3 (Periodic 5-Point Stencil):** Replaced `deepcopy` and nested grid loops with a fused 2D CUDA kernel using ping-pong device buffers and periodic boundary indexing, keeping all timestep iterations in GPU VRAM.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (`public_bench` max abs error: `6.39e-14`, max rel error: `3.08e-12`)
  - `public_bench` median wall time: **21.44 ms**
- **Notes / AI usage:** Used AI assistance for workflow guidance and CUDA kernel structure. Verified edge cases including `steps=0`, `N=0`, and all particles colliding on a single cell (`--verify-hack` passed with `max_rel=2.50e-15`).
