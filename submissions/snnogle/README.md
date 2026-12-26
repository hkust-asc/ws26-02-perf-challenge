# snnogle — LegacyFlow

- **Stack:** `pytorch/2.6-cu124`
- **Approach:** A PyTorch/CUDA port of the reference pipeline, with all computations kept in `float64` on one V100. The attention stage uses dense matmuls (`P @ M`, row-max-stabilized softmax) to compute the energy of each particle; energies are accumulated into the grid with `scatter_add_`, so duplicate coordinates add correctly. Each diffusion step applies the periodic five-point Laplacian with `torch.roll`, followed by the `tanh` and `sin` terms. The grid and energies are returned as CPU NumPy arrays. This is a correctness-first baseline with no custom kernels or reduced precision.

- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`, Tesla V100-PCIE-32GB, 4 CPUs, 8 GiB RAM):**

| Case | Shape `(N,D,H,W,T)` | Status | Time (ms) | Max abs error | Max rel error |
| --- | --- | --- | ---: | ---: | ---: |
| `smoke` | `(16,8,16,16,3)` | PASS | 275.91 | 1.42e-14 | 1.96e-15 |
| `public_small` | `(128,24,96,96,6)` | PASS | 3.79 | 3.55e-14 | 1.86e-14 |
| `public_medium` | `(256,32,128,128,10)` | PASS | 2.41 | 1.14e-13 | 3.21e-15 |
| `public_bench` | `(1024,64,512,512,20)` | PASS | 12.74 | 9.95e-14 | 1.24e-12 |

  All four public cases passed. Across the suite, the largest reported absolute error is **1.14e-13** and the largest reported relative error is **1.24e-12**.

- **Steady-state benchmark on `public_bench`:** 6.48, 6.58, 6.20, 5.78, 5.80 ms across the five seeded trials; **median wall time: 6.20 ms** (after one separate warmup).

- **Notes / AI usage:** AI assistance was used to explain the basic background of the performamce challenge and to draft this README from the evaluation output. No extra `steps=0` test is claimed. Duplicate grid coordinates are handled by the additive `scatter_add_` operation, not by overwriting cells.
