# LegacyFlow Evaluator Version Record and Performance Summary

## Version Overview

| Version | Time | Main Changes | Evaluator solution | Suite |
|---|---|---|---|---|
| v0.1 Baseline | 2026/12/14 15:49 | Phase 1: CUDA kernel + FlashAttention, no mixed precision, no Tensor Core; Phase 2: NumPy; Phase 3: CUDA kernel, one time step per kernel launch | `submissions/Ob3cure/solution.py` | public |
| v0.2 MultiStream | 2026/12/25 20:47 | Introduced multiple streams to hide memory-loading overhead | `solution/solution.py` | public |
| v0.3 Generalized FA + MultiStep Diffusion | 2026/12/26 06:59 | FA adds tiling along D; diffusion kernel supports 1/2/4 time steps per launch | `solution/solution.py` | public |

---

## v0.1 Baseline

**Time**: 2026/12/14 15:49  
**Description**: Baseline version, no finetuning applied.

- Phase 1: CUDA kernel, FlashAttention, no mixed precision, no Tensor Core
- Phase 2: NumPy
- Phase 3: CUDA kernel, every kernel launch handles one time step
- Possible improvement: every kernel launch handles multiple time steps through multiple halo

**Evaluator**: `solution=submissions/Ob3cure/solution.py`, `suite=public`

| Case | Shape (N,D,H,W,T) | Status | Time (ms) | MaxAbs | MaxRel |
|---|---|---:|---:|---:|---:|
| smoke | (16,8,16,16,3) | PASS | 145.43 | 7.11e-15 | 1.13e-15 |
| public_small | (128,24,96,96,6) | PASS | 0.93 | 3.20e-14 | 1.75e-13 |
| public_medium | (256,32,128,128,10) | PASS | 1.01 | 1.28e-13 | 1.26e-12 |
| public_bench | (1024,64,512,512,20) | PASS | 4.52 | 1.56e-13 | 2.29e-12 |

**Steady-State Benchmark on `public_bench`** (1 separate warmup + 3 distinct seeded runs)

| Trial | Time (ms) |
|---|---:|
| Trial 1 | 4.93 |
| Trial 2 | 3.48 |
| Trial 3 | 3.86 |
| **Median** | **3.86** |

---

## v0.2 MultiStream

**Time**: 2026/12/25 20:47  
**Description**: MultiStream-finetuned version
- Separated streams to handle dataloading and computation.

**Node**: `slurm-cn02`

**Evaluator**: `solution=solution/solution.py`, `suite=public`

| Case | Shape (N,D,H,W,T) | Status | Time (ms) | MaxAbs | MaxRel |
|---|---|---:|---:|---:|---:|
| smoke | (16,8,16,16,3) | PASS | 101.08 | 7.11e-15 | 1.13e-15 |
| public_small | (128,24,96,96,6) | PASS | 0.76 | 3.20e-14 | 1.75e-13 |
| public_medium | (256,32,128,128,10) | PASS | 0.80 | 2.27e-13 | 1.26e-12 |
| public_bench | (1024,64,512,512,20) | PASS | 5.68 | 1.56e-13 | 2.29e-12 |

**Steady-State Benchmark on `public_bench`** (1 separate warmup + 3 distinct seeded runs)

| Trial | Time (ms) |
|---|---:|
| Trial 1 | 1.69 |
| Trial 2 | 1.77 |
| Trial 3 | 1.68 |
| **Median** | **1.69** |

---

## v0.3 Generalized FA and MultiStep Diffusion

**Time**: 2026/12/26 06:59  
**Description**:

- FA is now achieved through tiling along D; previously it tiled only along N, which limited the maximum D.
- Each diffusion kernel can handle 1, 2, or 4 time steps.

**Node**: `slurm-cn02`

**Evaluator**: `solution=solution/solution.py`, `suite=public`

| Case | Shape (N,D,H,W,T) | Status | Time (ms) | MaxAbs | MaxRel |
|---|---|---:|---:|---:|---:|
| smoke | (16,8,16,16,3) | PASS | 94.25 | 7.11e-15 | 1.13e-15 |
| public_small | (128,24,96,96,6) | PASS | 0.77 | 3.55e-14 | 1.75e-13 |
| public_medium | (256,32,128,128,10) | PASS | 0.84 | 2.27e-13 | 1.26e-12 |
| public_bench | (1024,64,512,512,20) | PASS | 5.72 | 2.27e-13 | 9.23e-12 |

**Steady-State Benchmark on `public_bench`** (1 separate warmup + 3 distinct seeded runs)

| Trial | Time (ms) |
|---|---:|
| Trial 1 | 1.75 |
| Trial 2 | 1.84 |
| Trial 3 | 1.74 |
| **Median** | **1.75** |

---

## Version Comparison

| Version | Evaluator `public_bench` Time (ms) | Steady-State Median (ms) | Speedup vs. v0.1 steady state | Notes |
|---|---:|---:|---:|---|
| v0.1 Baseline | 4.52 | 3.86 | 1.00× | Baseline |
| v0.2 MultiStream | 5.68 | 1.69 | ≈2.28× | Multiple streams hide memory-loading overhead |
| v0.3 Generalized FA + MultiStep Diffusion | 5.72 | 1.75 | ≈2.21× | Generalized FA and multi-step diffusion; about 3.5% slower than v0.2 in steady state |