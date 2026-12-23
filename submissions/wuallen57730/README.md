# wuallen57730 — LegacyFlow

- **Stack:** `pytorch/2.6-cu124`, `cuda/12.4`, `gcc/13`. `build.sh` compiles `kernels.cu` with `nvcc -arch=sm_70` into `libkernels.so`, and `solution.py` loads it with `ctypes`. PyTorch handles only memory, streams and the cuBLAS DGEMM calls.
- **Approach:** custom CUDA kernels. The grid, scores and energies stay in FP64. Only the `tanh`/`sin` reaction term of the stencil uses FP32, and only where the error bound below holds.
  - Attention: I compute `T = P M` without the `1/√D` factor. Every path takes the raw dot product `T_i · P_j` and divides each score by `√D` with a correctly rounded division, the same way the reference computes `acc / sqrt(D)`. When the dot products are exact (integer inputs, for example), exactly tied scores stay tied. The path depends on `D`:
    - `D ≤ 16`: a fused kernel that never stores the N × N matrix. Softmax is shift-invariant, so each row is shifted by a Cauchy–Schwarz upper bound on its maximum. If any row's bound is more than 600 above its diagonal score, the call uses the cuBLAS path instead.
    - `16 < D ≤ 32`: a flash-style kernel with an online softmax that tracks the exact running maximum.
    - `D > 32`: cuBLAS computes the scores for a block of rows, a custom kernel replaces them in place with `exp(s − rowmax)` and sums each row, and a second DGEMM plus a normalisation gives the energy.
  - Scatter-add: FP64 `atomicAdd`, so every particle in a shared cell adds its energy.
  - Stencil: temporal blocking, up to 4 steps per launch. Each block sweeps up its rows with every time level two rows behind the previous one, and recomputes a halo so blocks stay independent. Recent rows live in registers; left and right neighbours go through shared memory.
  - Reaction term: `-0.1 tanh(c) + 0.05 sin(c)` is evaluated in FP32 at `float(c)`, with a first-order correction for the rounding of `c`.
    - An exhaustive check over every float in [-64, 64] gave at most 1.8e-8 error per evaluation. The bound uses 2.0e-8.
    - For `0 ≤ dt ≤ 1` a step amplifies an existing error by at most `1 + 0.05 dt`, so after `n` steps the error is at most `2e-8 · ((1 + 0.05 dt)^n − 1) / 0.05`. That is 1.8e-7 for 30 steps at `dt = 0.25`, against an absolute tolerance of 1e-6.
    - Cells with `|c| > 64` use the FP64 expression. If the bound for the whole run exceeds 5e-7, every cell does.
  - Transfers: large grids are split into row bands so that H2D, the stencil and D2H overlap.
    - Each band covers a parallelogram in (row, step) space, and the wrap-around triangle at row 0 is computed last. A band saves its edge rows at every step for the next band to read.
    - A time model picks the number of bands. It uses the PCIe bandwidth measured on the first call, because an x4 and an x16 link need different choices.
    - Outputs come back in reused pinned host buffers. A buffer is reused only after the caller has dropped every array or view that points into it.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS (max abs error 3.76e-9, max rel error 8.81e-5, the latter in cells whose reference is close to zero)
  - `public_bench` median wall time: 1.80 ms
- **Other checks:**
  - On my larger synthetic suite (attention-heavy N=8192, D=128; diffusion-heavy 2048² × 100 steps; collision-heavy N=16384 hotspot), the total on the same card is about 40 ms, down from about 45 ms for my first submission.
  - 48 large-`N` cases (`N` from 8192 to 20000, `D` from 8 to 128) and grids up to 40000 columns wide all pass.
  - The highest share of the tolerance used in an adversarial sweep of the stencil was 1.3%.
- **Notes / AI usage:** I developed this with AI assistance (Claude Code), reviewed the design and can explain each part. These edge cases pass `--verify-hack` (`HACK DEFENDED`):
  - the provided `example_hack.npz`;
  - 512 particles in one cell;
  - `steps = 0`;
  - a 2 × 2 grid with 30 steps;
  - inputs at the `max_abs_val` bound of 1e3;
  - `N = D = 1`;
  - a 200 × 37 grid with `steps = 30` and `dt = 0.25`.

  I also ran 100 seeds per `D` (8 to 128) of integer inputs within `HACK_BOUNDS` whose exact scores tie. All of them pass.
