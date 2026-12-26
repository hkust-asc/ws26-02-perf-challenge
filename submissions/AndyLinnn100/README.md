# AndyLinnn100 — LegacyFlow

- **Stack:** `python/3.12-sci` + `cuda/12.4` (Tesla V100 `sm_70`, `cuBLAS` + custom CUDA C++ kernels loaded via `ctypes`)
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`, `public_small`, `public_medium`, `public_bench`: all **PASS** (worst-case max abs error `1.71e-13`, max rel error `3.08e-12` — machine-epsilon FP64 accuracy)
  - `public_bench` median wall time: **2.22 ms** (trials: `2.22`, `2.25`, `2.23`, `2.20`, `2.20 ms`)
  - Adversarial check (`example_hack.npz`, `--verify-hack`): **PASS** (`[HACK DEFENDED]`)

---

## Why the Baseline (`legacy_sim.py`) Is Suboptimal

1. **Wrong asymptotic complexity in Phase 1a:** Computes $S_{i,j} = \frac{1}{\sqrt{D}}\sum_{a,b} P_{i,a} M_{a,b} P_{j,b}$ with a 4-deep nested loop in $O(N^2 D^2)$ instead of factoring $(P M) P^T$ in $O(N D^2 + N^2 D)$ (~90× more operations on `public_bench`).
2. **Pure Python interpreter & container overhead:** Converts NumPy arrays to nested Python lists via `.tolist()` and `copy.deepcopy`, boxes every scalar, and stores every pairwise score in a `dict` keyed by formatted strings (`f"score:{i}->{j}"`).
3. **Redundant memory allocations & zero hardware parallelism:** Re-allocates and deep-copies the full `(H, W)` grid on every reaction-diffusion timestep, runs scalar loops with `% H` / `% W` modulo arithmetic and scalar `math.exp`/`tanh`/`sin`, and leaves SIMD/BLAS/GPU hardware completely unused.

---

## What Changed in Each Phase (v1 — Pure FP64 CUDA Baseline)

### Host Bridge & Persistent Device Workspace (`solution.py`, `kernel.cu`, `build.sh`)
- Compiled `kernel.cu` directly for Volta (`nvcc -O3 -arch=sm_70 --shared -Xcompiler -fPIC -lcublas`) and invoked it through a minimal `ctypes` wrapper (`solution.py`), avoiding deep-learning framework dispatch overhead.
- Maintained a persistent `cublasHandle_t` and monotonically growing device scratch buffers (`ensure_buf`) across calls to eliminate per-call `cudaMalloc`/`cudaFree`/`cublasCreate` overhead while remaining strictly stateless with respect to outputs.

### Phase 1 — Factored Pairwise Attention & Particle Energy
- **Phase 1a & 1b (Factored GEMMs):** Factored $S = \frac{1}{\sqrt{D}} (P M) P^T$ into two `cublasDgemm` calls: $Q = \frac{1}{\sqrt{D}} P M$ (folding $\frac{1}{\sqrt{D}}$ into `cuBLAS`'s `alpha` parameter for free) followed by $S = Q P^T$. Used the column-major transpose identity $(AB)^T = B^T A^T$ to operate directly on NumPy's row-major layout with zero explicit transposes.
- **Phase 1c (In-place Warp-Reduced Softmax):** Implemented `softmax_rows_kernel` (1 block of 256 threads / 8 warps per row) with coalesced row traversal, register-level warp reductions (`__shfl_down_sync`), in-place overwrite of `d_S` (halving $O(N^2)$ VRAM usage), and multiplication by `1.0 / row_sum` instead of per-element FP64 division.
- **Phase 1d (Value Aggregation):** Computed $U = A P$ with a third zero-transpose `cublasDgemm`.

### Phase 2 — Fused Energy Reduction & Particle-to-Grid Scatter-Add
- Fused Phase 1e ($\text{energy}_i = \sum_d U_{i,d}^2$) and Phase 2 scatter-add into a single `energy_and_scatter_kernel`.
- Assigned **1 warp (32 threads) per particle** so lanes load $U_{i,d}$ contiguously across $D$ (coalesced global reads) and reduce via `__shfl_down_sync`.
- Used native V100 (`sm_70`) hardware FP64 `atomicAdd` so colliding particles at duplicate `(r, c)` coordinates always accumulate accurately.

### Phase 3 — Double-Buffered Periodic 2D 5-Point Stencil
- Implemented `stencil_step_kernel` with `16 × 16` thread blocks mapping `threadIdx.x` to column `c` for coalesced row reads/writes.
- Replaced per-step `deepcopy` allocations with **ping-pong double buffering** (swapping two device pointers each step) and skipped the loop entirely when `steps == 0`.
- Replaced expensive integer modulo `% H` / `% W` wrap-around with simple boundary conditionals (`r == 0 ? H - 1 : r - 1`, etc.), remaining exact even for minimal dimensions (`H = 2` or `W = 2`).

---

## Notes / AI Usage
- Developed with AI assistance for CUDA architecture, kernel design, and verification.
- Verified against all public tests (`smoke`, `public_small`, `public_medium`, `public_bench`) and `example_hack.npz` (high-magnitude inputs + all particles colliding on `(0, 0)`), and checked for `steps = 0`, non-contiguous inputs, and small periodic boundaries.
