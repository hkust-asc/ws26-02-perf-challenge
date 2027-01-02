# Operation LegacyFlow — V100-PCIE-32GB HPC Solver (`v12`)

A C++17 / CUDA (`sm_70`) / AVX2 / SSSE3 / OpenMP solver for **Operation LegacyFlow** (`ws26-02-perf-challenge`), targeting `1x Tesla V100-PCIE-32GB (sm_70, 150 W, 4 vCPUs AMD Ryzen Threadripper 1950X, 8 GiB RAM)`.

---

## Accuracy Contract

For every element of `final_grid` `(H, W)` and `energy` `(N,)` (both `float64`, finite on finite inputs, zero input mutation):

```text
abs(got - ref) <= 1e-6 + 1e-5 * abs(ref)
```

---

## What's What (Repository Layout)

| File / Folder | Lines | Role |
|---|---:|---|
| `solution.py` | 108 | Python `ctypes` entrypoint (`solve(P, M, grid, coords, steps, dt)`). Calls `lf_init()` once at import time, ensures contiguous `float64`/`int64` inputs, allocates 64-byte-aligned output grids from a **refcount-safe, lock-protected, pre-faulted 4-slot pool** (`<= 128 MiB`/slot) to avoid cold page faults, and serializes calls with `_SOLVE_LOCK`. |
| `legacyflow.cu` | 4,463 | All CUDA kernels, cuBLAS dispatch, stream/event orchestration, grow-only persistent `Workspace`, and `lf_init()` / `lf_solve()` C entrypoints. |
| `host_transfer.cpp` | 529 | Host-side SIMD/OpenMP routines (`-O3 -march=native -fopenmp`): AVX2/SSSE3 16→48B `int24` H2D packer with L2-aware non-temporal stores, AVX2 `c20` D2H decoder, AVX2 `f64↔f32` scans/casts, AVX2 non-temporal `host_stream_copy` for `P` chunks, parallel `memcpy`, and CPU `steps==0` scatter-add. |
| `legacyflow.h` | 61 | C ABI declarations (`lf_init`, `lf_solve`) and host-helper prototypes shared between `legacyflow.cu` and `host_transfer.cpp`. |
| `codec20.h` | 41 | Shared constants for the 20-bit tolerance-aware IEEE-754 bit-domain companding codec (`lf20::*`, 8 elements → 20 bytes = `2.5 B/elem`). |
| `build.sh` | 20 | Builds `host_transfer.o` (`g++ -O3 -march=native -fopenmp -fPIC -std=c++17`), compiles `legacyflow.o` (`nvcc -O3 -arch=sm_70 -std=c++17 -Xcompiler "-O3 -march=native -fopenmp -fPIC"`), and links `_legacyflow.so` with `-lcublas` and embedded CUDA/`libgomp` `-rpath`. |
| `modules.txt` | 2 | Slurm cluster environment modules (`python/3.12-sci`, `cuda/12.4`). |
| `benchmarks/` | — | Proxy benchmark & regression suites (`bench_proxy.py`, `ab_candidate.py`, `redteam_v9.py`, `redteam_v10.py`). |
| `docs/` | — | Historical design notes, optimization history (`v1`→`v11`), and lane reports. |

---

## High-Level Architecture

`lf_init()` initializes 5 non-blocking CUDA streams (`stream_h2d`, `stream_attn`, `stream_aux`, `stream_grid`, `stream_d2h`), one cuBLAS handle on `stream_attn`, pinned staging rings, grow-only device buffers, and glibc `mallopt(M_MMAP_THRESHOLD / M_TRIM_THRESHOLD, 128 MiB)` so repeated calls incur zero allocator churn.

```mermaid
flowchart LR
    IN["Inputs: P, M, grid, coords"] --> SEL{"Attention Selector"}
    SEL -->|"D <= 32, N >= 4096"| FA["Exact-FP64 FlashAttention (SHIFT / ONLINE)"]
    SEL -->|"N >= 2048, N^2*D > 1.5e8, D <= 256"| E1["Engine 1: Streamed-P + Folded K=6D Ozaki + Split-U"]
    SEL -->|"small / HACK_BOUNDS / fallback"| E2["Engine 2: Exact-FP64 Strip GEMM"]
    E1 -->|"ovf / >=25% flagged"| FB["Exact-FP64 Fallback (Flash D<=64 / Engine 2)"]
    E1 -->|"0 < flagged < 25%"| RC["Batched FP64 cuBLAS Row Recompute"]
    FA & E2 & FB & RC --> HT["Warp + Shared/Global FP64 Hash Scatter-Add"]
    HT --> ST{"Grid & Stencil Path"}
    ST -->|"H*W >= 2M, steps >= 32"| SK["Full-Duplex B-Panel Time-Skewed K=8 Stencil + int24 H2D / c20 D2H"]
    ST -->|"FP32 eligible"| F32["Full-Grid Register-Sliding K=8..1 FP32 Stencil (poly15 |c|<=1.5)"]
    ST -->|"non-finite / |grid|>4 / large steps"| F64["Exact-FP64 Stencil (K=4/2/1)"]
    SK & F32 & F64 --> OUT["Outputs: final_grid (H,W), energy (N,) FP64"]
```

---

## Phase-by-Phase Breakdown

### Phase 1: Particle Attention (`energy[N]`)

1. **Engine Selection (`lf_solve`)**
   - **Exact-FP64 Fused FlashAttention (`used_engine = 3`):** Selected directly when `D <= 32` (`LF_FLASH_MAX_D`, default `32`), `N >= 4096` (`LF_FLASH_MIN_N`), and `force_engine == 0`. Tiles `Q` and `P` in padded shared memory (`BM=32, BN=64`) with Markstein's correctly rounded `1/sqrt(D)` scaling (`lf_div_sqrtd`), choosing single-pass `SHIFT` mode when Cauchy–Schwarz `2*m_i <= 600` and `ONLINE` mode otherwise. Any non-finite input routes to Engine 2.
   - **Engine 1 — Folded Dyadic Ozaki + Split-U (`used_engine = 1`):** Selected when `!flash_cand`, `D <= 256`, `force_engine != 2`, and `(force_engine == 1 || (N >= 2048 && N²·D > 150,000,000))`.
   - **Engine 2 — Exact-FP64 Strip GEMM (`used_engine = 2`):** Default for smaller shapes (including all `HACK_BOUNDS` and `public` cases) and universal fallback (`B_strip = min(N, 2048)`).

2. **Expanding-L Streamed-`P` Overlap (Exact FP64)**
   - For single-strip Engine 1 solves with `N*D >= 512K`, `P` is sent in exact FP64 across 5 front-loaded row chunks (`{6.25%, 12.5%, 18.75%, 25%, 37.5%}`, falling back to 4 uniform chunks for smaller `N`) via AVX2 non-temporal `host_stream_copy` on `stream_h2d`.
   - As each chunk arrives, `stream_attn` immediately computes its `Q` rows, Ozaki slices (`prepare_ozaki_stacked_kernel`), and two disjoint blocks of the score matrix (`top-right` + `bottom strip`), hiding ~94% of `P` H2D behind Tensor Core GEMM execution with zero quantization loss.

3. **Folded Single-GEMM `K = 6·D_pad` Scores (`d_S`)**
   - `ozaki_smax_for_D(D)` rounds `S_max` up to a dyadic power of two (`512` for `D <= 255`, `256` for `D = 256`), making `inv2S = 1 / (2·S_max)` an exact power of two so FP16 `Q`-slot scaling introduces **0.0** rounding error.
   - One `cublasGemmEx(K = 6·D_pad, CUBLAS_COMPUTE_32F)` emits combined scores `s = hi + inv2S·lo` into a single FP32 buffer `d_S`. Dynamic strip sizing (`compute_bstrip`, 8 GiB budget) keeps `B_strip == N` through `N ≈ 34,000`.

4. **One-Pass Streaming Split Softmax (`ozaki_splitsm_stream_kernel`)**
   - One CTA per row (`512` threads for `N <= 8192`, `1024` above). Stages scaled scores in dynamic shared memory (up to ~94 KiB) so row-max and classification share a **single HBM read of `d_S`** (`4 B/elem`).
   - Splits keys relative to `shift = row_max + clamp(exact_margin - 4, 0, 16)` with `SPLIT_U_THR = 7.0f` and `drop_lim = -23.0f`:
     - `!(d <= 30.0f)`: traps NaN/Inf via `d_attn_flags[1]`.
     - `d >= -7`: computes IEEE `expf(d)` and appends an 8-byte `uint2` (`col`, `weight`) entry to `d_top_entries` (`MAX_TOP_PER_ROW = 4096`) via warp prefix-scan; stores uncapped `top_cnt[r]`.
     - `-23 <= d < -7`: emits **only** `A_tail_h` (`2 B/elem`, no secondary `A_tail_lo` buffer) via coalesced `uint2` (`half4`) stores — **`6 B/elem` total HBM traffic**.
     - `d < -23`: accumulates a transcendental-free upper bound (`exp_upper_bound`) into `d_drop_bound`.

5. **Single-GEMM Tail `U` + 3-Bucket Templated Sparse Top + Runtime Guards**
   - **Dense tail:** Single FP16 Tensor Core GEMM `U_tail = Ph_raw @ A_tail_h` (`cublasGemmEx`, FP32 accumulation).
   - **Sparse top (`sparse_u_top_f4_kernel<D_BUCKET>`):** Reads compact `float4` `d_P_f32` and 64-bit `uint2` `d_top_entries` via `__ldg`, accumulating in **FP64** (`fma`):
     - `D_BUCKET == 0` (`D_pad <= 64`): two 16-lane half-warps process 2 top entries concurrently (`2×` throughput on `D = 64`).
     - `D_BUCKET == 1` (`64 < D_pad <= 128`): 32-lane warp with 2-entry software-pipelined `__ldg` loads to hide L2 latency.
     - `D_BUCKET == 2` (`128 < D_pad <= 256`): dual-vector `u0`/`u1` accumulation.
   - **Zero-cost epilogue guard (`lane == 0`) & packed 8-byte sync (`d_attn_flags`):** Flags rows on truncation (`top_cnt > 4096`), omitted-mass overflow (`drop_err > 0.5·tol`), tail dominance (`tail_frac > 0.35`), severe `U`-cancellation, or non-finite state. On normal inputs, `flag_cnt == 0` (`0 ms` recompute). If `0 < flag_cnt < N/4`, `run_flag_recompute_cublas` recomputes only those rows in exact FP64; if `top_ovf != 0` or `flag_cnt >= N/4` (e.g., `M = 0`), `run_fallback_after_engine1` falls back to exact-FP64 FlashAttention (`D <= 64`) or Engine 2.

### Phase 2: Hotspot-Immune FP64 Scatter-Add

- `scatter_add_to_ht_kernel` merges same-cell particles within each warp (`__match_any_sync` + `__shfl_sync`), aggregates per-block collisions in a 512-slot shared-memory hash table, and flushes to a persistent global FP64 open-addressing hash table (`d_ht_keys`/`d_ht_vals`).
- `apply_ht_to_grid32_kernel` / `apply_ht_to_grid32_rows_kernel` applies updates in FP64 before casting to FP32. When `steps == 0`, the grid stays on CPU (`host_memcpy_omp` + `host_scatter_add_cpu`).

### Phase 3: Temporal-Blocked Periodic Stencil & Asymmetric PCIe Codecs

- **Register-sliding FP32 stencil (`stencil_tb_f32_reg_kernel` / `stencil_tb_f32_range_kernel`):** Temporal blocking with `K = 8, 6, 4, 2, 1`, `BH = 32`, `TW = BW + 2K = 128`, `blockDim = (128, 4)`, max shared-memory carveout. Slides `(up, c, dn)` in registers and evaluates `dt * (-0.1*tanh(c) + 0.05*sin(c))` via a drift-free degree-15 odd Horner polynomial on `|c| <= 1.5f` (exact `cold_g_f32` outside). Falls back to exact-FP64 `stencil_tb_f64_kernel` (`K = 4/2/1`) if `!isfinite`, `|grid| > 4.0`, `|P| > 16.0`, `max_energy > 1e5`, `steps > 4000`, or `dt ∉ [0, 0.25]`.
- **Full-duplex multi-panel time-skewing (`SKEW4`):** Active when `H*W >= 2,000,000`, `steps >= 32`, `H >= 128`, `(W & 7) == 0`, and `2*steps + 16 <= H` (keeping `1024×1024` hotspot grids on full-grid H2D hidden behind attention). Splits the grid into zero-redundancy cone, parallelogram, and wrap panels so H2D (`stream_grid`), stencil (`stream_aux`), `c20` pack + D2H (`stream_d2h`), and host decoding (persistent `d2h_worker_loop` guarded by RAII `D2HScopeGuard`) overlap continuously.
- **Asymmetric PCIe codecs (`H*W >= 524,288`):**
  - **H2D `int24` (`3 B/elem`, 2.67× smaller than FP64):** Uniform quantization over `[-2.0, 2.0]` packed 16→48B with SSSE3 `_mm_shuffle_epi8` and L2-aware NT stores (`host_f64_to_int24_scan`), unpacked on GPU via `float4` (`unpack_int24_to_f32_kernel`). Values in `(2.0, 4.0]` fall back cleanly to FP32 H2D.
  - **D2H `c20` (`2.5 B/elem`, 3.2× smaller than FP64):** 19-bit magnitude + 1-bit sign companding of `0.1 + |x|` in float32 bit space (`codec20.h`), with GPU overflow escape (`d_ovf_idx`/`d_ovf_val`) and AVX2 decoding (`host_c20_to_f64`) with NT stores for outputs `>= 2M` elements.

---

## `HACK_BOUNDS` Safety

Under the challenge's adversarial bounds (`N <= 1024, D <= 128, H,W <= 512, steps <= 30, dt <= 0.25, max_abs <= 1e3`):
- Engine 1 (`N >= 2048 && N²·D > 1.5e8`), FlashAttention (`N >= 4096`), `int24`/`c20` codecs (`H*W >= 524,288`), and `SKEW4` (`H*W >= 2,000,000`) are **unreachable**.
- Every `HACK_BOUNDS` input executes exact-FP64 Engine 2 + exact-FP64 hash scatter-add + drift-free FP32/FP64 stencil (with automatic FP64 grid fallback on `|grid| > 4`, `|P| > 16`, `max_energy > 1e5`, or non-finite values).

---

## Verified Public Evaluator Results (`slurm-cn01`, `v12`)

Measured with `python3 eval.py --solution submissions/snehashish090/solution.py --suite public --trials 5`:

| Case | Shape `(N, D, H, W, T)` | Status | Wall Time (ms) | `MaxAbs` | `MaxRel` |
|---|---|---|---:|---:|---:|
| `smoke` | `(16, 8, 16, 16, 3)` | PASS | `4.52` | `4.52e-06` | `7.28e-07` |
| `public_small` | `(128, 24, 96, 96, 6)` | PASS | `2.48` | `3.76e-06` | `3.97e-05` |
| `public_medium` | `(256, 32, 128, 128, 10)` | PASS | `0.47` | `2.56e-05` | `1.72e-03` |
| `public_bench` | `(1024, 64, 512, 512, 20)` | PASS | `3.29` | `1.04e-05` | `2.58e-03` |

- **Steady-state `public_bench` median:** **`1.20 ms`** (trials: `2.18, 2.27, 1.19, 1.17, 1.20 ms`).

---

## Build & Run (Slurm V100 Compute Node)

Always build and benchmark inside a GPU compute-node allocation (never on `slurm-head`, which has no V100 driver and a different CPU for `-march=native`):

```bash
# Request an exclusive V100 compute node
srun --gres=gpu:1 --cpus-per-task=4 --exclusive --time=00:30:00 --pty bash
module load python/3.12-sci cuda/12.4

# Run official public evaluator (auto-runs submissions/snehashish090/build.sh)
cd ~/ws26-02-perf-challenge
python3 eval.py --solution submissions/snehashish090/solution.py --suite public --trials 5

# Run adversarial HACK_BOUNDS suite (12/12 cases)
LEGACYFLOW_REPO_DIR=~/ws26-02-perf-challenge \
  python3 submissions/snehashish090/benchmarks/bench_proxy.py hack submissions/snehashish090/solution.py

# Run large proxy suites (vB, vD, vE) and attention stage profiling
python3 submissions/snehashish090/benchmarks/bench_proxy.py bench submissions/snehashish090/solution.py vB
python3 submissions/snehashish090/benchmarks/bench_proxy.py bench submissions/snehashish090/solution.py vD
python3 submissions/snehashish090/benchmarks/bench_proxy.py bench submissions/snehashish090/solution.py vE
LF_PROFILE_ATTN=1 python3 submissions/snehashish090/benchmarks/bench_proxy.py bench submissions/snehashish090/solution.py vE
```

---

## Environment Variables (Diagnostics & Tuning)

Production runs leave all variables unset.

| Variable | Default | Purpose |
|---|---|---|
| `LF_FORCE_ENGINE` | `0` (auto) | `1` = force Engine 1 (unconditional safety fallbacks still active); `2` = force exact-FP64 Engine 2 |
| `LF_FLASH_MAX_D` | `32` | Maximum `D` routed directly to exact-FP64 FlashAttention (`D <= 64` still uses FlashAttention on Engine 1 fallback) |
| `LF_FLASH_MIN_N` | `4096` | Minimum `N` for FlashAttention |
| `LF_FLASH_SHIFT_MIN_N` | `1024` | Minimum `N` for FlashAttention `SHIFT` mode |
| `LF_BAND_MODE` | auto | `skew` = force time-skewed stencil where geometrically valid; `full` (or `legacy`) = force non-skewed full-grid stencil |
| `LF_SKEW_MT` | auto | Override persistent D2H decode worker thread in `SKEW4` (`1` when `H >= 13*steps`, else `0`) |
| `LF_SKEW_P` | auto | Override `SKEW4` parallelogram panel count (`1..15`; default `8` when `H >= 13*steps`, else `2`) |
| `LF_I24_NT` | `2` (auto) | `int24` H2D store policy: `0` = temporal, `1` = non-temporal (`_mm_stream_si128`), `2` = auto (`<= 131,072` elems temporal) |
| `LF_HW_THREADS` | `1` | OpenMP thread count for host codec/scan loops (1 thread is optimal on single-die host DRAM) |
| `LF_PROFILE` | `0` | `1` = print per-solve stage timings (`[PROF]`, `[PROF2]`, `[SKEW4]`) |
| `LF_PROFILE_ATTN` | `0` | `1` = print attention kernel event breakdown (`[STATS]`, `[OPS]`, `[FLAGS]`, `[PROFA]`) |
