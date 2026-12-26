# hahahaha-cell — LegacyFlow

- **Stack:** `pytorch/2.6-cu124` (PyTorch CUDA, `float64`)
- **Approach:**
  - **Bottlenecks:** The baseline in `legacy_sim.py` uses nested Python loops and a string-keyed dictionary for the $N \times N$ score matrix, plus pure-Python loops for scatter-add and the 2D stencil.
  - **Stage 1 (particle energy):** Computed `(P @ M) @ P.T / sqrt(D)` on the GPU via cuBLAS, applied numerically stable row-wise `torch.softmax`, then `U = A @ P` and `energy = sum(U^2)`.
  - **Stage 2 (scatter-add):** Flattened the grid with `r * W + c` and used `index_add_` so particles sharing the same cell all accumulate safely.
  - **Stage 3 (5-point stencil):** Kept the grid on the GPU for all timesteps using `torch.roll` for periodic wrap-around boundaries and `torch.tanh` / `torch.sin` for the nonlinear terms, transferring data between CPU and GPU only once at the start and end.
  - Added a one-time CUDA/cuBLAS warmup at import time.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs `1.71e-13`, max rel `1.24e-12`)
  - `public_bench` median wall time: **5.61 ms**
- **Notes / AI usage:** Used an AI assistant to help design and draft the PyTorch GPU implementation; tested and verified on the cluster. Checked edge cases with `eval.py --verify-hack example_hack.npz` (all particles in one cell, large input magnitudes): PASS (`max_abs=1.82e-12`, `max_rel=2.83e-16`).

