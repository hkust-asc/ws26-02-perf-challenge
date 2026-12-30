# huangjerry114514 — Operation LegacyFlow

- **Stack:** `python/3.12-sci` + `cuda/12.4` (NVRTC + cuBLAS, no build hook needed).
- **Target:** one Tesla V100 PCIe 32 GB (`sm_70`). The implementation is FP64 CUDA,
  compiled at import time for the current device with NVRTC and timed with all
  transfers included.

## Approach

- **Attention:** `Q = P M` is computed once with cuBLAS DGEMM, reducing the score
  and value products from `O(N²D²)` to `O(ND² + N²D)`. Row softmax is in-place;
  rows up to 4096 entries use a four-slot register cache with adaptive block
  size (256/512/1024 threads), so each element is read once and written once.
  On Volta, the first large fast-path call measures
  a few score-tile heights with CUDA events and reuses the fastest choice for
  that shape. A conservative FP64 rounding bound and the most
  negative input grid value guard reassociation; risky inputs are recomputed in
  the exact left-to-right scalar order of `legacy_sim.py`.
- **Deposit:** FP64 `atomicAdd`, so duplicate coordinates accumulate.
- **Diffusion:** a shared-memory temporal tile advances `32×32` interior cells
  for multiple Jacobi steps per global-memory pass. The current default is
  radius 8 with 512 threads per block on non-Volta GPUs. On Volta (`sm_70`)
  the module import measures compiled radius 4/5/6/8 kernels with CUDA events
  on representative grids and selects the fastest for the actual device;
  import time is not counted and the same kernel is then used for every call.
  The complete diffusion sequence is captured as a CUDA Graph on its warmup
  call and replayed with one launch on later calls with the same shape.
  The reaction uses a degree-12 Chebyshev polynomial for
  `|x| <= 1.6`, an inline FP32 `tanhf` plus double-precision Cody-Waite `sin`
  path for moderate hotspot values, and the original functions beyond that.
- **Transfers / runtime:** grid and coordinate uploads run on a second stream
  after attention kernels are enqueued, overlapping the large pageable copy with
  GPU work. Reusable pinned output buffers are returned as NumPy views (weakref
  guarded so live outputs are never overwritten), avoiding a second device-to-
  host copy. All arithmetic in attention and diffusion accumulation is FP64.

## Results

### V100 PCIe run (`slurm-cn01`, Tesla V100-PCIE-32GB 32 GB, 150 W)

`python eval.py --solution submissions/huangjerry114514/solution.py --suite public --trials 5`

| Case | Status | Time (ms) | MaxAbs | MaxRel |
|---|---|---:|---:|---:|
| smoke | PASS | 6.96 | 3.60e-10 | 9.68e-11 |
| public_small | PASS | 2.08 | 5.41e-10 | 4.98e-09 |
| public_medium | PASS | 0.72 | 3.55e-10 | 4.99e-08 |
| public_bench | PASS | 16.12 | 9.48e-10 | 9.96e-08 |

- **`public_bench` median:** **2.04 ms** (5 trials: 3.88, 3.86, 2.04, 2.03, 2.01 ms).
- Supplied `make_hack_example.py` counterexample: PASS
  (`HACK DEFENDED`, max_abs=4.11e-10, max_rel=4.54e-10).
- 367-case stress suite on the same V100: **367/367 PASS** (2.8 s), including
  `steps=0`, `dt=0`, duplicate and cancelling deposits, non-contiguous inputs,
  odd H/W, periodic wrap, extreme finite P/M, near-tied logits, diffusion radii
  4/5/6/8, reaction branch boundaries and large-grid reference checks.
- On-device autotune selected diffusion radius **4** (V100 sum-of-medians:
  r4 16.88, r5 17.52, r6 19.31, r8 19.36 ms) and tile height 2048 for
  `N=2048,D=128`, 512 for `N=1024,D=64`.
- Synthetic hidden-size checks on the same V100 (not the private judge suite):
  attention `N=2048,D=128` 1.47 ms, diffusion `1511×1523, T=80` 15.07 ms,
  hotspot-style `2048×2048, T=160` 32.58 ms.

### Local correctness run

All four public cases also passed on the development RTX 5060 (limits are
`atol=1e-6, rtol=1e-5`); that GPU was used only for correctness checks.

## AI usage and checks

An AI coding assistant was used for design, implementation, testing and this
write-up. Edge cases checked locally included zero steps, zero `dt`, duplicate
and cancelling deposits, non-32-multiple grid sizes, small torus dimensions,
large finite features, tied softmax rows, non-contiguous inputs and retained
output views.
