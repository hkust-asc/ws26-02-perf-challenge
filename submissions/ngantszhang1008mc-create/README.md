# LegacyFlow — ngantszhang1008mc-create

**Target** · One V100, `python/3.12-sci` and `cuda/12.4`. The build hook compiles a shared library for `sm_70`. No extra downloads are needed.

## Approach

- **Attention.** Compute `Q = P M` once. Two more FP64 cuBLAS products give `Q Pᵀ / √D` and the weighted features. This reduces the main work from O(N²D²) to O(ND² + N²D). Each row subtracts its maximum before exponentiation. Query slabs bound the score buffer to about 1 GiB. Only scratch capacity, streams and the cuBLAS handle persist between calls.
- **Cancellation.** Large products can nearly cancel in the original sum. A magnitude check on particle and metric norms enables a second pass on such inputs. Scores close enough to the row maximum to influence softmax are recomputed in the reference loop order with separate FP64 multiplies and adds. The screening thresholds are heuristic. Dense ties can make this path expensive.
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

The local CPU median on `public_bench` was **16.76 ms** over five fresh inputs (16.71, 17.00, 16.29, 16.76, 16.89 ms). The official suite has three different workloads. No V100 timing is claimed here.

CUDA 12.4.131 compiled and linked the GPU build for `sm_70` on a local Linux ARM64 host. A separate CPU simulation of the CUDA lane logic with OpenBLAS also passed all four public cases. Extra checks included the provided one-cell example, odd dimensions, near-cancelling logits, all six fresh public seeds and a multi-slab input. The simulation cannot validate GPU scheduling, hardware performance or driver behaviour.

**AI use.** OpenAI Codex assisted with algorithm design, implementation, numerical tests and documentation.
