# Operation LegacyFlow

**Stack** — `pytorch/2.6-cu124`, FP64 with a NumPy fallback when CUDA is unavailable.

## Approach

- Compute Q = P @ M once. Split Q into row blocks to limit each score matrix to approximately 256 MiB. Each row still attends to all particles. Apply scaled row-wise softmax, multiply by P and sum squared features.
- Accumulate energy at repeated coordinates using index_put_ with accumulate=True on CUDA and np.add.at on CPU.
- Use four periodic shifts to compute the Laplacian. Finish the full right-hand side before updating the grid. Zero steps preserve the deposited field.
- Keep intermediate tensors on the GPU until both results are returned as NumPy arrays.

## Public evaluation

Tesla V100 PCIe 32 GB (v100_pcie), 4 allocated CPUs, 8 GiB host RAM. Command was `python3 eval.py --solution solution.py --suite public --trials 5`.

| Case | Status | Max absolute error | Max relative error |
|---|---|---:|---:|
| smoke | PASS | 1.42e-14 | 1.96e-15 |
| public_small | PASS | 2.84e-14 | 3.95e-14 |
| public_medium | PASS | 8.53e-14 | 3.21e-15 |
| public_bench | PASS | 1.14e-13 | 1.24e-12 |

After a separate warmup, public_bench took 8.62, 6.53, 6.26, 5.87 and 5.88 ms. **Median 6.26 ms.** The public suite included duplicate-coordinate cases.

## AI assistance

ChatGPT generated the optimized implementation and documentation and assisted with testing and interpreting the results.
