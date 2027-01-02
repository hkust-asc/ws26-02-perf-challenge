# Matthechan005 — LegacyFlow

- **Stack:** `pytorch/2.6-cu124` + `cuda/12.4` (native kernels built in `build.sh` with
  `nvcc -O3 -gencode arch=compute_70,code=sm_70`).
- **Approach:**
  - Full FP32 was tested and rejected: while single GEMMs are fast, FP32 score/softmax errors are
    amplified by the row softmax and fail the public tolerance on `public_bench`.
  - Precision policy: keep inputs, `Q`, `S`, softmax rowmax/subtract/sum/normalize, `A`, `U`,
    energy, scatter, grid state and stencil updates in FP64. Use FP32 only for `exp` (after FP64
    rowmax subtraction), `tanh`, and `sin` after a double-precision Cody-Waite range reduction.
  - Attention uses cuBLAS FP64 GEMMs (`Q = P@M`, scaled `Q`, `S = Q@P.T`), with an in-place fused
    CUDA row-softmax kernel and a warp-per-row FP64 energy kernel.
  - Scatter uses a custom CUDA kernel with native double `atomicAdd`, avoiding a device-side grid
    clone and index kernels.
  - Stencil uses a custom CUDA temporal-blocked shared-memory kernel (`32x16` tile, 4 steps per
    launch, periodic wrap handled for arbitrary `H`/`W`, including `H=2`/`W=2` and `1x1`).
  - Grid/coords H2D copies run on a second CUDA stream overlapped with attention; their device
    buffers are allocated before attention temporaries and the transfer stream waits on an entry
    event, preventing caching-allocator reuse races. Energy/grid D2H outputs use pinned host
    memory with asynchronous copies and one final synchronization.
  - Pure-PyTorch fallback is included for CPU / missing native library.
- **Public results (`v100_pcie`, `eval.py --suite public --trials 5`):**
  - `smoke`: PASS — max abs `1.65e-07`, max rel `3.23e-08`
  - `public_small`: PASS — max abs `2.98e-07`, max rel `6.19e-06`
  - `public_medium`: PASS — max abs `7.47e-07`, max rel `1.05e-05`
  - `public_bench`: PASS — max abs `1.43e-06`, max rel `2.84e-05`
  - `public_bench` median wall time: **2.49 ms** (trials: 3.73, 5.57, 2.49, 2.39, 2.37 ms)
- **Additional validation:** 21 custom cases all PASS (max error ratio ≤ 0.011 of tolerance),
  including duplicate/all-in-one-cell coordinates, `steps=0`, `dt=0`, `H=2`/`W=2`, non-square,
  odd dimensions, `1x1`, cancellation, `N=2048` attention stress, near-tied large logits,
  huge-scale values, and a large 3-workload synthetic suite (attention/diffusion/repeated grid
  writes) all PASS against a fresh FP64 reference. The example `--verify-hack` case reports
  `[HACK DEFENDED] Target PASSED`.
- **Development record & AI usage:**
  - **AI tool:** OpenCode coding assistant with shell/SSH access to the cluster, supervised and
    directed by the submitter. No other contestants' code or solutions were read or copied.
  - **Workflow record:**
    1. Read the official `README.md`, `spec.py`, `legacy_sim.py` and `eval.py`; derived the
       GEMM-based attention formulation and identified the three stages' cost model.
    2. Implemented a vectorized FP64 PyTorch baseline and a stage-isolation precision harness.
       Tested FP32 (full and per-stage), 48-bit storage/significand, and 24-bit packed formats;
       rejected full FP32 after it failed `public_bench` tolerance.
    3. Built an FP32 PyTorch attempt with per-stage timing, profiled it locally and on the V100,
       and identified stencil kernel launches, blocking transfers and softmax overhead as the
       main bottlenecks.
    4. Implemented the final precision-safe CUDA path in `kernel.cu` / `solution.py`, then
       iterated on fused softmax/energy kernels, temporal-blocked stencil, pinned D2H outputs and
       transfer-stream overlap based on V100 profiling.
    5. Validated with the public evaluator (`eval.py --suite public --trials 5`), a 21-case
       adversarial harness, the supplied `--verify-hack` example, a large synthetic 3-workload
       benchmark matching the scoring protocol, and the official submission layout checker.
  - **Edge cases checked:** `steps=0`, `dt=0`, duplicate coordinates/all particles in one cell,
    periodic wrap with `H=2`/`W=2`, non-square and odd shapes, `1x1`, zero `P`, tiny scores,
    cancellation/large-scale values, near-tied large logits.
