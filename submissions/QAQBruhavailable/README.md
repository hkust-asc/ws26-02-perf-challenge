# QAQBruhavailable — LegacyFlow Submission

## Environment

- Module: `pytorch/2.6-cu124`
- Job ID: `5807`
- Node: `slurm-cn01`
- GPU: `Tesla V100-PCIE-32GB`
- Dtype: `float64`

## Phase 1

Original four nested loops with time complexity of N^2 D^2

Improvement:

I used pytorch cuda to perform two matrix multiplication (P @ M) @ P.T and the time complexity will be ND^2 + N^2D.

Formula to calculate my matrix multiplication:

For an m × n matrix multiplied by an n × p matrix: we will have m*n entries and each entries have p addition so it will be m*n*p.

I used softmax to prevent overflow of exp by subtracting row max.

## Phase 2

I used index_add_from pytorch to perform accumulation.

And index_add require one dimension array so I flatted 2d array into 1d.

It will accumulate duplicate coordinate. It replaces the Python loop over particles and lets the GPU process updates in parallel with atomic adds.

## Phase 3

I used torch.roll to obtain the four periodic neighbors. This replaces explicit loops and handles periodic wrap-around at the grid edges. And we can perform this action on gpu to have better performance.

## Besides

Not data is transferred between gpu and cpu during the phase to prevent memory bound case. The data only transferred before and after the phase. This prevent unnecessary time for data transferring.

## AI Assistance

This code was built with the assistance of Opus 5.6 AI.

## Results

Running `eval.py --suite public`:

- `smoke`: PASS, max abs `1.42e-14`, max rel `1.96e-15`
- `public_small`: PASS, max abs `2.84e-14`, max rel `3.95e-14`
- `public_medium`: PASS, max abs `1.14e-13`, max rel `8.39e-14`
- `public_bench`: PASS, max abs `1.14e-13`, max rel `1.24e-12`

Steady-state `public_bench` trials:

- Trial 1: `7.09 ms`
- Trial 2: `6.80 ms`
- Trial 3: `6.97 ms`
- Trial 4: `6.82 ms`
- Trial 5: `6.82 ms`

Median wall time on `public_bench`: **6.82 ms**

Note: this 6.82 ms is the public benchmark result. Official leaderboard ranking uses the hidden large suite.

Hack check:

`python3 eval.py --verify-hack example_hack.npz --solution solution.py`

Result: `[HACK DEFENDED] Target PASSED`, exit code `1`.

## Submitted files

- `solution.py`
- `modules.txt`
- `README.md`
