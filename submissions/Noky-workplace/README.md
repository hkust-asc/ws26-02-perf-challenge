# Noky-workplace — LegacyFlow

- **Stack:** `python/3.12-sci`, `gcc/13`, `cuda/12.4` (CUDA C++ and cuBLAS)
- **Precision:** attention and the grid are FP64. Two places use less: the reaction term for `|u| ≤ 2` (FP32 polynomial) and grid transfers (32-bit fixed point). Both are described below.

## Approach

The main idea is that upload, computing and download overlap.

1. **Attention starts before all of `P` has arrived.** `P` is sent in 5 parts. When a part arrives, the GPU does every new query–key pair that is now possible and adds it to the running sums. The full N×N matrix is never stored. `|score| ≤ ‖M‖·max|p|²/√D` shows when `exp(score)` cannot overflow. Otherwise a second version subtracts the row maximum.
2. **Diffusion is a pipeline over bands of 576 rows.** A band is diffused through all steps as soon as it has arrived, and its row range moves up by one row per step. Finished rows are sent back while the next band is computed.
3. **Up to 6 diffusion steps per pass.** Each block loads a 64×48 tile into shared memory. The valid area shrinks by one cell per step.
4. **Polynomial instead of `tanh` and `sin`.** For `|u| ≤ 2`, the reaction term is an FP32 polynomial with an error below 7e-9. It is multiplied by `dt` and added to FP64 values. Outside that range, or when `steps·dt > 16`, FP64 functions are used.
5. **Smaller transfers.** Grid values are sent as 32-bit fixed point, with an error of at most 2⁻³¹ on upload and 2⁻³⁰ on download. A chunk with a value that does not fit is sent as FP64. The program measures the PCIe speed once, and packs the download only on a slow link.

## Results

`eval.py --suite public --trials 5` on a `v100_pcie` GPU with a PCIe x4 link:

- `smoke`, `public_small`, `public_medium`, `public_bench`: all PASS.
- `public_bench` median: **2.43 ms**.

Larger cases with sizes I made up, on the same GPU:

| Case | First version | This version | Largest error / tolerance |
|---|---:|---:|---:|
| N=10240, 512×512, 20 steps | 16.07 ms | 10.45 ms | 0.06% |
| N=1024, 2048×2048, 160 steps | 46.20 ms | 15.87 ms | 0.11% |
| N=8192, 1024×1024, 160 steps, hotspots | 23.99 ms | 13.10 ms | 0.11% |

Errors are measured against a separate NumPy FP64 reference. I also compared with it on:

- 400 random inputs within `HACK_BOUNDS`, half of them with a grid that cancels the particle energy: 0 wrong.
- 79 random larger shapes that go through the pipeline: 0 wrong, largest error 0.19% of the tolerance.

## What did not work

- **FP32 attention:** energy passed, but the final grid failed on 7 of 10 `public_bench` inputs. Grid values close to zero leave only about 1e-6 of allowed error.
- **FP32 diffusion that stores only the change since the start of a pass:** accurate enough, but not faster than FP64.
- **Low-order Taylor expansion of the softmax:** scores reach about ±23, so it would need about 50 terms.

## Known limit

Inputs with tied scores around 1e12 can fail. Rounding in the reference is then larger than the tolerance, so an extended-precision calculation disagrees with it too.

## AI usage

I used ChatGPT and Claude for analysis, code and tests. I ran the GPU jobs on the cluster myself.
