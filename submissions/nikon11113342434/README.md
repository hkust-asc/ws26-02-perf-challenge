# nikon11113342434 — LegacyFlow

**Stack:** `pytorch/2.6-cu124`. The solver uses float64 throughout, selects CUDA
when available and runs the same operations on CPU otherwise.

## Approach

1. Compute `P @ M` once and scale by `1 / sqrt(D)`. Process up to 512 query
   rows at a time. Each row still compares against all `N` particles, so the
   softmax denominator includes every particle. Multiply the weights by `P`
   and sum the squared features to obtain each energy. At `N = 10,240`, the
   score and weight blocks together need 80 MiB instead of 1,600 MiB for two
   full tables. This saves temporary storage; it still computes every pair.
2. Copy the grid and flatten each coordinate to `row * width + column`.
   `scatter_add_` accumulates every deposit, including repeated indices.
3. Use `roll` along both axes for periodic neighbors. Compute all rates from
   the old field before updating it in place. With zero steps the deposited
   grid is returned directly.

## Public results

Local CPU run on macOS arm64, Python 3.9.6, PyTorch 2.6.0 (4 threads),
NumPy 2.0.2. The V100 and hidden suite have not been tested.

```sh
python3 -B eval.py --solution submissions/nikon11113342434/solution.py --suite public --trials 5
```

| Case | Result | Max absolute error | Max relative error |
| --- | --- | ---: | ---: |
| `smoke` | PASS | 1.42e-14 | 1.90e-14 |
| `public_small` | PASS | 6.75e-14 | 5.02e-13 |
| `public_medium` | PASS | 1.14e-13 | 1.45e-11 |
| `public_bench` | PASS | 4.55e-13 | 7.06e-12 |

`public_bench` median: **14.58 ms** (one warmup, then 15.21, 15.55, 14.50,
14.58 and 14.40 ms). These timings apply only to the local public benchmark.

The supplied all-particles-in-one-cell example passed. An additional 52
local cases matched `legacy_sim.solve` within tolerance and preserved the
inputs, including zero steps, zero `dt`, narrow grids and a partial last
block with 513 particles.

**AI usage:** GPT-6.3 Astra in OpenCode wrote this initial implementation,
ran the local checks and prepared this report.
