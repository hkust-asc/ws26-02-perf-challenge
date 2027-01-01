# LegacyFlow — honlamhuang-collab

## Environment

- GPU: Tesla V100 PCIe 32GB
- Module: `pytorch/2.6-cu124`
- Precision: float64

## Implementation

I replaced the nested loops in the particle interaction
calculation with matrix multiplication. I first computed
`Q = P @ M`, then calculated the attention scores using
`Q @ P.T / sqrt(D)`.

I used `torch.softmax` for row-wise normalization and
calculated the energy of each particle by summing the
squared features. The attention calculation is divided
into blocks of 2048 rows to reduce memory usage.

For the particle-to-grid update, I converted the coordinates
into one-dimensional indices and used `index_add_` to
handle particles sharing the same position.

For the diffusion step, I used `torch.roll` to implement
periodic boundary conditions and updated the grid using
values from the previous time step.

## Public Results

Tested on `v100_pcie` using
`python3 eval.py --suite public --trials 5`.

| Case | Status | Max Abs Error | Max Rel Error |
|---|---|---:|---:|
| smoke | PASS | 1.42e-14 | 1.96e-15 |
| public_small | PASS | 2.84e-14 | 3.95e-14 |
| public_medium | PASS | 1.14e-13 | 1.01e-13 |
| public_bench | PASS | 1.14e-13 | 1.24e-12 |

**Median runtime: 5.95 ms**

## AI Usage

I used ChatGPT for assistance with wording, coding
conventions, mathematical formulas and parts of the
implementation.
