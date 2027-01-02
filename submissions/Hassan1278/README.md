# Hassan1278 — LegacyFlow

- **Stack:** `pytorch/2.6-cu124` + `cuda/12.4`. CUDA C++17 for Volta (`sm_70`) with cuBLAS, cuFFT and OpenMP, compiled by `build.sh` and loaded with `ctypes`. PyTorch itself is not used; its module provides the cuFFT library.
- **Idea in one line:** mixed-precision attention, a temporally blocked stencil, and a **multistep extrapolation in logarithmic time** that computes 107 instead of 160 updates once the field is smooth.
- **Time:** `public_bench` median **0.88 ms** on PCIe x16 and **1.45 ms** on x4. The synthetic broad suite takes 22.8 to 24.5 ms on x16, depending on the state of the node.

## Files

| File | Content |
|---|---|
| `solution.py` | `solve()`, `ctypes` interface, pool of page-locked result arrays |
| `solver.cu` | control flow: strips, whole grid, fallbacks, C interface |
| `attention.cuh` | stage 1: scores, softmax, energies |
| `deposition.cuh` | stage 2: deposition, assembly of strips |
| `stencil.cuh` | stage 3: temporally blocked FP32 stencil and FP64 reference stencil |
| `extrapolation.cuh` | stage 3: multistep extrapolation, planning and kernel |
| `spectral.cuh` | stage 3: spectral steps for very long runs |
| `transfer.cuh`, `common.cuh` | host-device transfers, error handling, device buffers |

## Algorithm

### 1. Particle energy

1. `Q = P·M/√D` is formed once in FP64, which reduces the score cost from O(N²D²) to O(ND² + N²D).
2. Queries are processed in panels of 4096, so the full N×N matrix is never stored.
3. For `N > 2048` and `max(|P|, |M|) ≤ 8`, the scores `Q·Pᵀ` use FP32 `SGEMM`. The softmax kernel subtracts the row maximum and recomputes the dominant scores in FP64: every key within 4 of the maximum, and those between 4 and 8 below it when there are at most 64. A row with more than 512 dominant keys refines all keys within 8 of the maximum.
4. A second `SGEMM` forms the weighted sums. Normalization and the squared norm use FP64.
5. All other inputs use the same pipeline entirely in FP64.

### 2. Deposition

FP64 `atomicAdd`, so repeated coordinates accumulate correctly. For large grids the deposits are kept in a separate FP64 array and added to each strip.

### 3. Stencil

- **Temporal blocking, K = 8.** Each block loads a 96×64 tile, computes 8 updates and writes the 80×48 core (overlapped tiling). A thread keeps 8 vertically adjacent cells in registers and shares them through shared memory. `__launch_bounds__` limits the kernel to 40 registers, so two blocks fit on each SM.
- **Reaction term.** `0.05·sin(u) − 0.1·tanh(u)` is evaluated as `u·(t·q(t) − 0.05)` with `t = u²`. `q` has degree 4 for `|u| ≤ 1` and degree 8 for `|u| ≤ 2`. Larger values call `sinf` and `tanhf`. The shorter polynomial is selected per warp.
- **Strips.** Grids from about one million cells are split, if they are tall enough for the ghost rows, into up to 8 strips with one ghost row per computed update on each side. Upload, computation and download of different strips overlap on three CUDA streams.

### 4. Multistep extrapolation in logarithmic time

Once the field is smooth, the update rate `f(u)` changes slowly, and roughly like a low-order polynomial in `log n`, where `n` is the step number. The solver evaluates `f` only at selected steps and keeps the last three rates per cell. With the current rate this gives four nodes `n₀…n₃`, and `m` explicit Euler steps are combined into one:

```
u(n+m) = u(n) + dt · Σₗ wₗ · f(u(nₗ)),     wₗ = Σ_{j=n}^{n+m−1} Lₗ(log j)
```

`Lₗ` are the Lagrange polynomials on `log n₀ … log n₃`. The weights sum over discrete steps instead of integrating, so the method approximates the reference's Euler updates and not the exact differential equation. It is a variable-step relative of Adams–Bashforth. Each evaluation needs only direct neighbours, so it works with temporal blocking: the cell and its three rates travel as one `float4` in 64×64 tiles.

- **Start:** at `n·dt = max(3, E/15)`, where `E` is the largest cell value after deposition (for strips: the largest deposit).
- **Step length:** `m·dt ≈ 0.1`, and 0.15 from `n·dt = 6`. A step never exceeds half of the interval covered by the remembered rates.
- **Error control:** in every tile pass the predicted rate is compared with the computed one, scaled by the grading tolerance. A residual above the limit discards the result, and the grid is repeated with every update.

### 5. Spectral steps for very long runs

If `H` and `W` have only the factors 2, 3, 5 and 7 and `steps·dt` is well above 10, the solver can switch to Fourier space. The linear part of any number of updates is then a multiplication per mode. The nonlinear remainder is sampled at five earlier steps and extrapolated in `log n` with a predictor–corrector scheme. Its weights are 24-term Chebyshev expansions in the symbol of the stencil. A residual check falls back to ordinary updates.

A cost model selects this method only where it should beat section 4. On 2048² with `dt = 0.05` that is the case from about 1,200 steps, and 2,400 steps take 29.7 ms instead of 44.7 ms.

### 6. Transfers

- Uploads pass through six reused 256 KiB page-locked buffers. The host converts the grid to FP32 while copying.
- On links above 6 GB/s (measured once), the GPU converts results to FP64 and writes them directly into page-locked NumPy arrays. A buffer is reused only after the caller has released the previous result. On slower links FP32 is transferred and converted on the host.

## Precision and fallbacks

| Condition | Path |
|---|---|
| `N ≤ 2048` or feature values above 8 | FP64 attention |
| Initial grid beyond ±1.6 | FP64 stencil with library `sin` and `tanh`, energies recomputed in FP64 |
| High deposits, few steps or large `dt` | every update is computed |
| More than `100 + 32000·dt` consecutive FP32 updates | FP64 stencil, because rounding errors add up when `dt` is small |
| Residual of the extrapolation too large | result discarded, every update is computed |

## Public results

Tesla V100 PCIe 32 GB, 4 vCPUs, `eval.py --suite public --trials 5`:

| Case | Status | Max abs error | Max rel error |
|---|---|---:|---:|
| smoke | PASS | 4.52e-06 | 1.06e-06 |
| public_small | PASS | 3.76e-06 | 1.05e-04 |
| public_medium | PASS | 2.56e-05 | 5.31e-04 |
| public_bench | PASS | 1.04e-05 | 2.29e-03 |

`public_bench` trials: 5.38, 0.84, 0.90, 0.86, 0.88 ms on x16 and 4.99, 1.31, 1.45, 1.54, 1.30 ms on x4. The supplied example for `--verify-hack` is defended.

**Synthetic broad suite.** Problem sizes as described in pull request 10, inputs from the public generator, medians of five trials. The x16 range covers several sessions. Errors are relative to the tolerance `1e-6 + 1e-5·|reference|`.

| Workload | x16 | x4 | Largest error |
|---|---:|---:|---:|
| attention: N=10240, D=128, 512², 10 steps | 9.0–9.6 ms | 11.3 ms | 31 % |
| diffusion: N=1024, D=32, 2048², 160 steps | 7.8–8.3 ms | 12.1 ms | 14 % |
| hotspot: N=8192, D=64, 1511×1523, 80 steps | 6.1–6.5 ms | 9.2 ms | 7 % |

**Stress tests.** None of these exceeded the tolerance:

- 58,989 random inputs within the counterexample bounds, compared with a separate FP64 version. The worst error was 52 % of the tolerance.
- 1,688 difficult grids with up to 2,500 steps (checkerboards, edges, clustered and repeated deposits, `dt` from 0.004 to 0.075), compared with FP64. 1,104 of them used the extrapolation or the spectral steps. The worst error was 58 %.
- Forced failures of both residual checks on nine grids. The results match those with every update.

## Limitations

- Attention is the largest part of the time. It uses FP32 instead of the Tensor Cores.
- Start times and step lengths of the extrapolation come from experiments, not from a proven error bound.
- Long runs with a small `dt` and high deposits need the FP64 stencil, which is several times slower.

## Credits and AI usage

Staging buffers inspired by wylited.

Code, tests, and text were assisted by Claude Code.
