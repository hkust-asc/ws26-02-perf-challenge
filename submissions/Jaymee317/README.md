# Jaymee317 — LegacyFlow
- **Stack:** `pytorch/2.6-cu124`
- **Approach:** Vectorized Phase 1 pairwise attention via PyTorch matrix multiplications, used `scatter_add_` on flat indices for Phase 2 duplicate-safe particle deposition, and vectorized Phase 3 periodic 5-point reaction-diffusion with `torch.roll` in FP64 on CUDA.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs/rel error: 1.14e-13 / 1.24e-12)
  - `public_bench` median wall time: 6.02 ms
- **Notes / AI usage:** Used AI assistance for PyTorch vectorization. Checked `steps=0` and duplicate particle coordinates.
