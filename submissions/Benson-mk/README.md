# Benson-mk — LegacyFlow

**Post-deadline v28 checkpoint.** The 16,676 V100 calls and 376 additional
representative cases passed. Peak tolerance use across both was 77.37%.
The 56 eligible sparse cases matched every FP64 reference energy and saved
80.60% at the median against v27. Ordinary synthetic Broad measured
11.8237 ms versus 11.9701 ms. The official **11.700083 ms** belongs to `c356a3f`.
[Verification and trade-offs](REVIEW.md#v28-sparse-query-reuse-in-ordered-fp64-attention)

The correction window ended at 00:00 HKT on 29 December 2026.
This research update follows that cutoff. Organizer acceptance and
regrading are unconfirmed.
The public evaluator passed all four cases on a 150 W V100 PCIe ×16.
The public benchmark medians were **0.74 ms** over 3 trials and **0.83 ms** over 5 trials.
[Original pooling correction](REVIEW.md#fp64-pooling-correction) ·
[Checkpoint history and trade-offs](REVIEW.md)

## How the solver works

I used `python/3.12-sci` and `cuda/12.4`. The build hook compiles a C++17
shared library for Volta (`sm_70`) with cuBLAS, OpenMP and AVX2. The
Python entry point uses `ctypes` and returns two FP64 NumPy arrays.

- **Particle energy** starts with an FP64 projection. For eligible
  particle sets, the solver scores the first group while the remaining
  rows upload. It visits higher-norm keys early within each group.
  It streams all query–key pairs through Volta
  Tensor Cores, pools low weights as it goes and marks larger weights
  in a bitmap. A second kernel recomputes marked scores in FP64, combines
  the two sums and adds each energy to its grid cell with an FP64 atomic.
  Weak peaks and long lists trigger dense evaluation of the row.
- **Precision checks** cover feature range, key diversity, score range,
  refined weight, deposited energy and the grid near each deposit.
  The FP64 refinement margin accounts for particle count, score spread
  and cancellation near deposits. Direction histograms screen repeated
  keys. An attention failure retries precise attention with separately
  guarded diffusion. Grid or combined failures trigger full FP64 recovery
  using the original arrays.
- **Scalar recovery** accumulates sensitive rows with Neumaier correction.
  For up to 128 features, the CPU lists nonzero metric positions in
  row-major order. Each GPU block computes the rounded query products
  in slices of up to 512 and reuses them across keys. Longer lists use
  transposed keys when available. The full scalar loop covers empty
  lists, unsupported dimensions and out-of-range values.
  On repeated queries the GPU compares every input bit with one
  representative in the same tile before copying a completed pooled
  result. Every particle still contributes to its own grid coordinate.
  For up to four distinct complete feature rows on supported full-precision
  inputs, the CPU computes a table of ordered scores. It retains all keys
  in their original order for normalization and pooling.
  With at most 32 nonzero metric entries, up to four distinct queries
  on the active metric rows can also share this work. All value columns
  and all key occurrences still participate in the pooled vector.
- **Diffusion** uses eight-step FP32 sweeps on eligible fields. After
  an initial sequence of ordinary updates, smooth bands can use an
  eight-stage approximation to 16 updates. With many writes concentrated
  at a few sites, the solver can evolve the background separately and
  recompute the affected regions with all deposits. Other paths include
  four-step patches and FP64 evaluation. CUDA Graphs reuse launch plans.
  Each call uploads fresh inputs and computes every output.
- **Transfers** overlap CPU packing, GPU computation and downloads.
  One CPU worker packs 128 or 256 feature rows per slot in signed fixed
  point. Large fields use 24-bit values. The grid ring can reuse two
  slots on either local or alternate staging memory. A single eligible
  out-of-range value can use a reserved code with its original FP64
  value passed separately. Additional exceptions trigger a retry. Output buffers
  share a 256 MiB budget across idle entries and retained arrays.
  Measured link bandwidth guides the choice between packed grid output
  and direct FP64 downloads. The solver synchronizes before returning.

## Long FP64 trajectories

The fallback can advance four steps per tile on fields with at least
65,536 cells, 32 rows and 64 columns, subject to the launch limits. This
path requires 32 to 512 steps, a positive time step of at most 0.25 and
total simulated time at most 12. It uses two adjacent values per lane,
switching to scalar loads for odd widths or a misaligned address. The
centers in [−3, 3] use a degree-six rational approximation in the square
of the value. Two FP64 residual corrections refine a reciprocal seed.
Larger magnitudes and the final one to three steps use the original
sine and hyperbolic tangent. Short trajectories use the original update
throughout. [Accuracy and runtime](REVIEW.md)

## Earlier v12 public results

Each evaluation used one V100 32 GB at 150 W, four vCPUs and 8 GiB of
host memory. Each process ran one warmup and five distinct timed inputs,
including transfers and synchronization. All runs passed `smoke`,
`public_small`, `public_medium` and `public_bench`. The largest public
absolute and relative diagnostics were `1.89e-6` and `5.81e-3`. Both
outputs met the per-element tolerance `1e-6 + 1e-5 × abs(reference)`.

| V100 | PCI bus | Linux CPU and memory placement | Median public_bench |
| --- | --- | --- | ---: |
| PCIe ×16 | `0b` | 0, 4, 1, 5, NUMA 0 | 1.38 ms |
| PCIe ×4 | `0a` | 0, 16, 1, 17, NUMA 0 | 1.06 ms |
| SXM2 ×8 | `41` | 8, 24, 9, 25, NUMA 1 | 0.83 ms |
| SXM2 ×8 | `42` | 8, 9, 10, 11, NUMA 1 | 0.89 ms |

The table shows one validation process per card. The ×16 process took
2.67, 2.79, 0.69, 0.73 and 1.38 ms. Across ten fresh processes the
scores ranged from 0.68 to 0.96 ms. Three more batches of four fresh
processes during v14 testing gave v12 medians of 0.830, 0.825 and
0.820 ms. The evaluator prints each trial to 0.01 ms. The middle two
process scores can average to a half-step.
[Timing variability and output allocation](REVIEW.md#public-timing-variability)

## Reproduce the public run

I ran from the repository root in a one-GPU Slurm allocation. On this
cluster the driver exposed just the assigned card. Using its UUID also
worked when Slurm GPU 1 appeared as CUDA ordinal 0.

```bash
module load python/3.12-sci cuda/12.4
mapfile -t cards < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
if [[ "${#cards[@]}" == 1 ]]; then
    export CUDA_VISIBLE_DEVICES="${cards[0]}"
fi
python3 eval.py --solution submissions/Benson-mk/solution.py --suite public --trials 5
```

## AI usage and checks

I used OpenAI Codex for development, tuning and verification. I also
tested optimization suggestions from a Claude review. I studied
nooobkevin's use of graphs, input checks, selective attention refinement
and temporal blocking. I implemented and benchmarked my own variants.
[Earlier solver](https://github.com/nooobkevin/ws26-02-perf-challenge/tree/522523f78bbb067875fe9d679ce1034fe00996ce/submissions/nooobkevin) ·
[Later solver](https://github.com/nooobkevin/ws26-02-perf-challenge/tree/8569e9fdf26b12c8c9f0af84ac36cb8d72bbe5c4/submissions/nooobkevin)

I checked
the supplied hotspot counterexample, two shared-cell cancellation cases,
large and tied scores, extreme finite values, periodic band boundaries,
odd dimensions, long trajectories, zero steps and retained output views.
I checked two additional cancellation cases against the original scalar
solver. One puts all 1,024 particles in one cell. The other uses 1,024
distinct cells. In both, small errors in particle energy can add up at
a neighboring cell whose reference value is close to zero.
