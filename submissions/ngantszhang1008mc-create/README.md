# LegacyFlow — ngantszhang1008mc-create

**Target** · One V100, `python/3.12-sci` and `cuda/12.4`. The build hook compiles a shared library for `sm_70`. No extra downloads are needed.

## Approach

- **Attention.** Compute `Q = P M` once. Two more FP64 cuBLAS products give `Q Pᵀ / √D` and the weighted features. This reduces the main work from O(N²D²) to O(ND² + N²D). Each row subtracts its maximum before exponentiation. Query slabs bound the score buffer to about 1 GiB. Only scratch capacity, streams and the cuBLAS handle persist between calls.
- **Cancellation.** FP64 reassociation can change a near tie. Even a small energy error can become significant when repeated deposits cancel a negative initial cell. `accuracy.h` estimates a feature error δ from the particle norms and a weighted norm of the metric. For each computed energy E, the estimated error is δ(2√E + δ). The check accounts for the most negative initial value, amplification over time and particles sharing a site. When needed, the GPU recomputes scores close to the row maximum in the original scalar order. Large estimated errors select that path on the first pass. This is a numerical safeguard with extra cost on dense ties.
- **Deposits.** A warp sums the squared features for each particle. FP64 atomic adds retain all deposits at repeated coordinates. Zero steps or zero `dt` still include the deposits.
- **Field.** A warp loads a 32 × 12 strip with a periodic halo. Two updates leave 28 × 8 valid outputs. Lanes exchange horizontal neighbours with shuffles, and vertical neighbours stay in registers. A final single step handles odd counts. For |x| ≤ 1.6, a degree-12 Chebyshev interpolant in x² approximates the reaction divided by x. The largest absolute error in the reaction over 1,000,001 evenly spaced samples was 2.0e-11. Larger magnitudes use `tanh` and `sin` directly.

## Public results

Run from the repository root with the two modules loaded on a compute node.

```bash
python3 eval.py --solution submissions/ngantszhang1008mc-create/solution.py --suite public --trials 5
```

Local CPU build on Apple M5 Pro, Accelerate, Python 3.12.16 and NumPy 2.5.5. Both returned arrays were checked together.

| Public case | Status | Max absolute error | Max relative error |
| --- | --- | ---: | ---: |
| smoke | PASS | 2.32e-12 | 1.50e-11 |
| public_small | PASS | 5.20e-12 | 4.91e-09 |
| public_medium | PASS | 7.52e-12 | 4.99e-08 |
| public_bench | PASS | 1.26e-11 | 4.18e-08 |

The local CPU median on `public_bench` was **17.72 ms** over five fresh inputs (17.31, 18.77, 17.80, 17.23, 17.72 ms). The official suite has three different workloads. No V100 timing is claimed here.

CUDA 12.4.131 compiled and linked the GPU build for `sm_70` on a local Linux ARM64 host. A separate CPU simulation of the CUDA lane logic with OpenBLAS also passed all four public cases. Both local paths passed the supplied one-cell example and 138 further checks, including odd dimensions, near-cancelling logits, repeated deposits into a negative cell, all six fresh public seeds and a multi-slab input. The simulation cannot validate GPU scheduling, hardware performance or driver behaviour.

**AI use.** OpenAI Codex assisted with algorithm design, implementation, numerical tests and documentation.
