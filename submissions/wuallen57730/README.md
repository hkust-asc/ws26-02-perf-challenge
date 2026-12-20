# wuallen57730 — LegacyFlow

- **Stack:** `pytorch/2.6-cu124`, `cuda/12.4`, `gcc/13`. `build.sh` compiles `kernels.cu` with `nvcc -arch=sm_70` into `libkernels.so`, and `solution.py` loads it with `ctypes`. PyTorch handles only memory, streams and the cuBLAS DGEMM calls.
- **Approach:** custom CUDA kernels in FP64 throughout, computing the same maths as `legacy_sim.py`.
  - Attention: I compute `T = P M` without the `1/√D` factor. Every path takes the raw dot product `T_i · P_j` and divides each score by `√D` with a correctly rounded division, the same way the reference computes `acc / sqrt(D)`. When the dot products are exact (integer inputs, for example), the scores are bitwise equal to the reference's, so exactly tied scores stay tied. The path depends on `D`:
    - `D ≤ 16`: a fused kernel that never stores the N × N matrix. Softmax is shift-invariant, so each row is shifted by a Cauchy–Schwarz upper bound on its maximum. If that bound is more than 600 above the row's diagonal score, the row falls back to the exact path.
    - `16 < D ≤ 32`: a flash-style kernel with an online softmax that tracks the exact running maximum.
    - `D > 32`: cuBLAS computes the scores for a block of rows, a custom kernel replaces them in place with `exp(s − rowmax)` and sums each row, and a second DGEMM plus a normalisation gives the energy.
  - Scatter-add: FP64 `atomicAdd`, so every particle in a shared cell adds its energy.
  - Stencil: one fused kernel per step, with the reference's order of operations and libm `tanh` and `sin`. Each thread keeps the up, centre and down values in registers and reads left and right through the read-only cache.
  - Transfers:
    - PCIe on the test node measured about 3.2 GB/s, so on large grids the copies take about as long as the computation. I split the grid into row bands and run them through a time-skewed pipeline in which H2D, the stencil steps and D2H overlap on three streams.
    - Each band computes a parallelogram of cells in (row, step) space, and the wrap-around triangle at row 0 is computed last. Every cell is computed once from the same inputs as in the full-grid loop, so the result matches that loop bit for bit.
    - A small time model picks the number of bands. With one band the pipeline is off.
    - Outputs come back in reused pinned host buffers. A buffer is reused only after the caller has dropped every array or view that points into it.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs error 1.71e-13, max rel error 3.08e-12)
  - `public_bench` median wall time: 2.07 ms
- **Other checks on the same node:**
  - On my larger synthetic suite (attention-heavy N=8192, D=128; diffusion-heavy 2048² × 100 steps; collision-heavy N=16384 hotspot) the total is about 51 ms, compared with about 319 ms for a plain PyTorch FP64 version.
  - 48 large-`N` cases (`N` from 8192 to 20000, `D` from 8 to 128) all pass.
- **Notes / AI usage:** I developed this with AI assistance (Claude Code), reviewed the design and can explain each part. These edge cases pass `--verify-hack` (`HACK DEFENDED`):
  - the provided `example_hack.npz`;
  - 512 particles in one cell;
  - `steps = 0`;
  - a 2 × 2 grid with 30 steps;
  - inputs at the `max_abs_val` bound of 1e3;
  - `N = D = 1`;
  - a 200 × 37 grid with `steps = 30` and `dt = 0.25`.

  I also ran 400 seeds per `D` (8 to 128) of integer inputs within `HACK_BOUNDS` whose exact scores tie. All of them pass.
