# AngusSteak — LegacyFlow

- **Stack:** `python/3.12-sci` + `cuda/12.4`. `build.sh` compiles `kernel.cu` and `host.cpp`; `solution.py` calls the library through `ctypes`.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs error 1.44e-5, max rel error 6.91e-4)
  - `public_bench` median wall time: **1.61 ms**

The largest relative errors are in cells whose reference value is close to zero, where the `1e-6` absolute term applies.

## Approach

**Attention (FP64).** cuBLAS `dgemm` computes the scores, a custom kernel applies the row softmax in place, and a second `dgemm` forms the weighted sums. Rows are processed in chunks, so the score matrix stays near 1 GiB for large N. Attention is queued before the grid upload so the two overlap.

**Scatter.** `atomicAdd` on FP64 cells, so particles sharing a cell all count.

**Stencil.** Each GPU block loads a 64×32 tile, including a 3-cell halo, into shared memory and advances 3 steps before writing back its core. This cuts traffic to GPU memory. Grids smaller than a tile use a plain one-step kernel. Cell values are FP64; only `tanh` and `sin` are evaluated in FP32.

**Transfers.** These were the main bottleneck on large grids. The V100 PCIe on `slurm-cn01` reported a PCIe 3.0 link running at x4, and pinned copies measured about 3.3 GB/s. The grid therefore travels as FP32 in both directions through a ring of pinned buffers, with multithreaded conversion on the CPU overlapping the copies.

**FP64 fallback.** If any input grid value exceeds 8 in magnitude, the transfers and the reaction term switch to FP64. Large values of opposite sign can cancel to near zero, where FP32 rounding could exceed the tolerance.

## What each change gained

Median of 7 runs on `v100_pcie`. These workloads are my own guesses at the three official types, not the official suite.

| Version | Attention | Diffusion | Grid writes | Total |
| --- | ---: | ---: | ---: | ---: |
| FP64 transfers, one step per pass | 11.18 ms | 29.77 ms | 6.77 ms | 47.72 ms |
| + FP32 grid transfers | 11.26 ms | 21.33 ms | 4.96 ms | 37.55 ms |
| + 3 steps per pass, 64×32 tiles (submitted) | 10.64 ms | 18.65 ms | 4.92 ms | 34.21 ms |

- Attention: N=8192, D=128, 256×256 grid, 5 steps
- Diffusion: N=256, D=32, 2048×2048 grid, 100 steps
- Grid writes: N=4096, D=64, 1024×1024 grid, 20 steps, particles concentrated on a few cells

Other tile settings (3, 5 and 8 steps on 64×64 tiles) totalled 34.43 to 35.93 ms.

**Tried and rejected:** FP32 attention. With FP32 scores it failed the tolerance. With FP64 scores but FP32 weights and sums it saved about 1.5 ms, but used 37.5% of the allowed error. A small relative error in a large energy spreads to neighbouring cells, where it can cancel to near zero and stand out.

## Edge cases checked

53 extra cases pass, using at most 13.5% of the allowed error:

- `steps=0`, `dt=0`, `dt=0.25`, a single particle, and grids 2 cells high or wide
- all particles in one cell, including a corner
- grid sizes at and just past tile and block boundaries
- grid values up to 1000, and very large energies
- 22 attention cases across different D and scales of P and M
- 10 cases where large energies cancel against negative cells

Small cases were compared with `legacy_sim.py`. The larger ones used a vectorised NumPy FP64 reference that was itself checked against `legacy_sim.py` on the small cases. Results returned by earlier calls were also confirmed to stay intact after later calls.

## AI usage

The implementation, tests and this write-up were produced with Claude Code (Anthropic), working on the ASC cluster.
