# mapsilon — LegacyFlow

- **Stack:** `pytorch/2.6-cu124`
- **Approach:** all three stages run on the GPU in FP64 with PyTorch; there is no native code to build.
  - **Attention:** computes `Q = P M / sqrt(D)` once, then processes blocks of query rows against all keys, so the full N x N score matrix is never needed in memory. Softmax is written out by hand (subtract row max, exp, normalise) because `torch.softmax` on FP64 is unreliable for some odd row lengths in PyTorch 2.6.
  - **Block size:** 512 MiB of scores, chosen by timing 64 MiB to 8 GiB on a V100 PCIe at N = 8192, 16384 and 32768. It was 2.8% faster overall than 256 MiB, and larger blocks gained under 0.5%.
  - **Scatter:** `index_add_` on the flattened grid, so particles sharing a cell all count.
  - **Stencil:** periodic neighbours through `torch.roll`.
  - **Transfers:** the grid and coordinates upload on a second CUDA stream while attention runs on the main stream.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs/rel error: 1.71e-13 / 1.24e-12)
  - `public_bench` median wall time: 5.85 ms
- **Notes / AI usage:** Claude Code helped debug and write parts of the solution, wrote the block-size timing script and drafted this README. Edge cases checked against an FP64 reference: `steps=0`, `dt=0`, N = 1, all particles in one cell, odd N, and large input values.
