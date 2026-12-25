
# lyy-ust — LegacyFlow

## Stack

- pytorch/2.6-cu124
- PyTorch CUDA with FP64 computation

## Approach

### Stage 1: Particle Energy

- Reformulate pairwise particle interactions as
  matrix multiplication: S = (P @ M) @ P.T / sqrt(D).
- Use GPU-accelerated matrix multiplication.
- Apply numerically stable row-wise softmax.
- Process attention scores in blocks to reduce
  peak GPU memory consumption.
- Compute particle energy using squared Euclidean norms.

### Stage 2: Scatter Add

- Use NumPy add.at to accumulate particle energy.
- Correctly handle duplicate particle coordinates.
- Preserve all particle contributions to the grid.

### Stage 3: Periodic Five-Point Stencil

- Vectorize grid updates using PyTorch CUDA operations.
- Use torch.roll to implement periodic boundaries.
- Read all cell values from the previous iteration.
- Perform all computations in double precision.

## Public Results

Hardware: v100_pcie (Tesla V100-PCIE-32GB)

Command:

`python3 eval.py --solution solution.py --suite public --trials 5`

| Case | Status | Time (ms) | MaxAbs | MaxRel |
|---|---|---:|---:|---:|
| smoke | PASS | 259.57 | 1.42e-14 | 1.96e-15 |
| public_small | PASS | 3.92 | 2.84e-14 | 3.95e-14 |
| public_medium | PASS | 2.42 | 1.14e-13 | 5.04e-14 |
| public_bench | PASS | 13.72 | 1.14e-13 | 1.24e-12 |

All four public correctness checks passed.

### Steady-State Benchmark

| Trial | Wall Time (ms) |
|---|---:|
| 1 | 6.42 |
| 2 | 6.93 |
| 3 | 6.68 |
| 4 | 6.78 |
| 5 | 6.58 |

**Public benchmark median wall time: 6.68 ms.**

## Counterexample Check

- Status: HACK DEFENDED — Target PASSED
- Shape: N=37, D=13, H=19, W=23
- Steps: 4
- dt: 0.05
- Time: 251.97 ms
- Maximum absolute error: 2.91e-11
- Maximum relative error: 1.91e-15
- Exit code: 1

The provided counterexample with duplicate particle
coordinates passed the correctness check.

## Notes / AI Usage

ChatGPT was used to assist with mathematical
derivations, algorithm design, code generation,
environment configuration, debugging and documentation.

The implementation is designed to handle periodic
boundaries, duplicate coordinates and zero update steps.

Hidden-suite performance has not yet been evaluated.
