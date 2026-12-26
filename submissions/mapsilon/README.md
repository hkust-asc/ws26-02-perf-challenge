# mapsilon — LegacyFlow

- **Stack:** `pytorch/2.6-cu124`. `kernel.cu` is compiled when `solution.py` is imported, using the NVRTC library that comes with PyTorch, so there is no `build.sh`.
- **Approach:** all three stages run on the GPU in FP64.
  - **Attention:** PyTorch. Computes `Q = P M / sqrt(D)` once, then processes blocks of query rows (256 MiB of scores each) against all keys. Softmax is written out by hand (subtract row max, exp, normalise).
  - **Scatter:** `index_add_` on the flattened grid, so particles sharing a cell all count.
  - **Stencil:** a CUDA kernel that does up to four time steps per launch. Each block loads a 64 x 32 tile into shared memory, including a halo four cells wide, and writes back the 56 x 24 cells it owns. The grid in GPU memory is read once per four steps instead of once per step.
  - **Fallback:** if `kernel.cu` cannot be compiled, a message goes to stderr and the stencil runs in PyTorch.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs/rel error: 1.71e-13 / 3.08e-12)
  - `public_bench` median wall time: 2.92 ms (previous version of this PR: 5.85 ms)
- **Stencil alone, 20 steps on `v100_pcie`:** 0.28 ms against 3.23 ms in PyTorch at 512 x 512, and 2.65 ms against 44.93 ms at 2048 x 2048.
- **What did not work:** `kernel.cu` also contains a fused attention kernel with an online softmax. It is correct, but on the V100 it was slower than PyTorch at N = 16384, D = 64 (64.46 ms against 37.92 ms), so `KERNEL_FROM` keeps it switched off.
- **Notes / AI usage:** the kernels were written by completing guided course notebooks, which supplied the surrounding code and the class that compiles and launches them. Claude Code helped with debugging, wrote the test scripts, applied the final settings and drafted this README. Edge cases checked against an FP64 NumPy reference: `steps=0`, `dt=0`, N = 1, a 2 x 2 grid, all particles in one cell, odd row lengths, large input values, and running without `kernel.cu`.
