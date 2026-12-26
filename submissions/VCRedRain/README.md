# TODO-github-handle — LegacyFlow

- **Stack:** `python/3.12-sci` + `cuda/12.4` (native CUDA through `ctypes`)
- **Attention:** `Q = PM/√D`, then `S = QPᵀ` and `U = AP` as cuBLAS FP32 GEMMs over chunks of rows. A row of ones
  appended to `P` makes the second GEMM return the softmax denominator too. Entries above about 1% of the row maximum are
  recomputed and summed in FP64; the GEMM only sums the small remainder.
- **Scatter-add:** one owner particle per occupied cell gathers all deposits in FP64, so duplicates never get lost and the
  cell is rounded once.
- **Stencil:** FP32 with overlapped temporal blocking. Each block loads a tile plus halo into shared memory and takes 8 steps
  before writing back. `-0.1 tanh + 0.05 sin` is one odd polynomial whose degree follows the largest value in the tile;
  tiles above 1.6 use `tanhf`/`sinf` for the large cells.
- **Transfers:** pinned FP32 staging in bands, overlapped with GPU work on separate streams.
- **Safety:** a per-row error estimate re-runs attention in FP64, and a strongly negative initial grid uses an FP64 stencil.
  Buffers are reused between calls; results never are.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):** ALL PASS, run on the cluster
  - `smoke`, `public_small`, `public_medium`, `public_bench`: 6.65ms, 0.71ms, 0.44ms, 2.92ms
  - `public_bench` median wall time: 1.36 ms
- **Notes / AI usage:** The solution is developed with Claude Code. Edge cases checked: `steps=0`, `dt=0`, `N=1`, 1×1 and 2×W grids,
  duplicate coordinates, large scores, large and negative grids.
