# nouvya — LegacyFlow

- **Environment:** `pytorch/2.6-cu124`
- **Optimizations:**
  - Phase 1: Replaced 4 nested loops with matmul `(P @ M) @ P.T / sqrt(D)` and stable `softmax`.
  - Phase 2: Used CUDA `index_add_` to accumulate duplicate coordinates.
  - Phase 3: Vectorized 2D 5-point reaction-diffusion (periodic boundaries) with PyTorch GPU tensors.
- **Public test results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: All PASS (max abs error `1.71e-13`, max rel error `1.24e-12`)
  - `public_bench` median time: **6.16 ms**
- **Note / AI tools:** AI assisted with vectorization and GPU porting. Verified `steps=0`, `N=0`, and duplicate coordinates (`--verify-hack` passed).
