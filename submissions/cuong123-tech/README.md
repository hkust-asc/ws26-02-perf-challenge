# cuong123-tech — LegacyFlow

- **Stack:** `pytorch/2.6-cu124`
- **Approach:**
  - **Phase 1 (attention / energy):** Replace Python nested loops with batched GEMM (`P @ M @ P.T / sqrt(D)`), row-wise stable softmax, then `energy = ||A @ P||^2` per particle. On GPU, all tensors stay in FP64 on CUDA.
  - **Phase 2 (scatter):** Accumulate particle energy onto the grid with `scatter_add_` on flattened indices so duplicate `(row, col)` coordinates sum correctly.
  - **Phase 3 (diffusion):** Vectorized periodic 5-point stencil via `torch.roll`, in-place update with `tanh` / `sin` reaction terms. CPU fallback uses the same math in NumPy when CUDA is unavailable.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5` on `slurm-cn01`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs/rel error ≤ ~1e-12 on bench)
  - `public_bench` median wall time: **~6 ms**
- **Notes / AI usage:** Cursor AI assisted with vectorization, PyTorch CUDA port, and cluster benchmarking. Checked `steps=0` early return and duplicate coordinates via scatter accumulation.