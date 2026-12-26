# Englanddriver - LegacyFlow

## Environment
- PyTorch 2.6.0 + CUDA 12.4
- Tesla V100-SXM2 32GB
- FP64 precision

## Approach
- Replace nested Python loops with GPU matrix multiplication.
- Use torch.softmax for numerical stability.
- Use index_put_ with accumulation for duplicate coordinates.
- Use torch.roll for periodic boundary conditions.
- Transfer both outputs back to NumPy.

## Public Results
All four public correctness tests passed.

| Case | Result | Time |
|---|---|---|
| smoke | PASS | 372.57 ms |
| public_small | PASS | 3.90 ms |
| public_medium | PASS | 2.41 ms |
| public_bench | PASS | 12.05 ms |

Steady-state benchmark (5 trials):
6.21, 5.86, 5.60, 5.05, 5.44 ms

Median: 5.60 ms

Maximum absolute error: 1.14e-13
Maximum relative error: 1.24e-12

## AI Usage
ChatGPT assisted with algorithm optimization,
code generation, debugging and documentation.
The implementation was tested on the ASC cluster.
