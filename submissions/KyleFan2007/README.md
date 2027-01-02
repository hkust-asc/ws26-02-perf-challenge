# KyleFan2007 — LegacyFlow CUDA candidate

This branch targets a Tesla V100 PCIe (sm_70), 4 vCPUs, PyTorch 2.6 with CUDA 12.4 and cuBLAS. The optimized path is experimental. A real nvcc build and V100 validation are pending.

## Public results and verification status

The previous implementation at `6729f1c` passed all four public references on a V100 PCIe. Its separate seven-run comparison measured a median of 3.164 ms on `public_bench`, including transfers and synchronization. That measurement belongs only to the previous PyTorch plus single-step CUDA implementation. There is no GPU time or leaderboard result for this candidate yet.

Development checks for this revision used host-side models.

- The FP64 attention and approximate grid model passed all four public references and 112 synthetic cancellation tests. An independent simulation of the three-step tile passed 88 cases, including odd widths, periodic boundaries and remainder steps.
- Nine synthetic attention tests covered different scales, collisions and large matrices. In a sensitivity experiment that perturbed accumulations toward zero every 16 products, the largest elementwise error was 0.208 times the tolerance or less. This model substitutes host matrix multiplication for cuBLAS. Tensor Core rounding may differ.
- A further 78 tests of the FP32 tile agreed bitwise with the corresponding untiled host update. Sixteen full-size synthetic tests with two seeds and different time increments combined the attention model and FP32 diffusion. The largest error was 0.261 times the tolerance or less. A tiny time increment and a dense high-amplitude plateau produced failures in exploratory FP32 tests. The dispatcher now restricts FP32 to a narrower range.
- A separate CPU comparison of the update function at 2048 by 2048 over 160 steps reached 0.0112 times the tolerance with both grid transfers rounded to FP32.
- Clang parsed the host and sm_70 CUDA paths with mock declarations. A temporary host test checked the Python/C ABI and output lifetime. Neither check builds or executes the GPU kernels.

## Where the work goes

1. **Attention.** Use cuBLAS for the projection and work on row slabs. For sufficiently large aligned inputs at moderate scale, split features and projected queries into half-precision leading terms and residuals. A Tensor Core GEMM estimates logits using the leading product and both first-order corrections. Recompute every logit within 6.5 of its row maximum in FP64, including its weighted numerator. Scale the remaining weights by a power of two and split them into leading terms and residuals. Two Tensor Core products per slice of up to 4096 keys keep the leading term and its corrections separate until the FP64 merge. Both portions share a double-precision normalization factor.
2. **Accuracy safeguards.** Eight warps split a flagged row and merge their online softmax states in FP64. A large tail, a flat distribution, too many important terms or low energy can trigger that path. Other sizes and scales use FP64 slabs. Small problems, large magnitudes and strongly negative deposit sites can trigger scalar-order score evaluation to limit cancellation. These tests are heuristics. Adversarial inputs and differences in reduction order remain risks.
3. **Repeated coordinates.** Warp matching combines contributions for each distinct target before an FP64 atomic add. Contributions from other warps still accumulate.
4. **Diffusion.** Each thread keeps a 2 by 2 patch. A 64 by 32 tile exchanges neighbors in shared memory for up to five FP32 steps or three FP64 steps and writes only its valid interior. Paired accesses require alignment. A single-step kernel covers small grids and remaining iterations. The reaction on [-1.6, 1.6] uses an odd polynomial with two FP64 FMA chains or a shifted polynomial for FP32. Larger values use sin and tanh. Long integrations and nonstandard time increments use the single-step library-function path.
5. **Transfers.** Nonblocking streams overlap the field upload with attention. Short stable runs with bounded input grids can send FP32 grid values over PCIe and recover FP64 before depositing energy. Large results can travel back in FP32 stripes while the CPU expands earlier stripes into fresh float64 arrays. Grid deposits stay FP64. For large bounded grids with sparse deposits, 8 to 160 steps and time increments from 0.025 to 0.125, the fast path can switch to FP32 after deposition. Long runs have additional load limits. The native context reuses scratch allocations and stream resources. Every invocation reads new inputs and synchronizes both streams before returning.

## Reproduce on the cluster

Run the following from this branch's repository root on the Slurm head node. The job requests one V100 PCIe for at most five minutes and writes `legacyflow-<jobid>.out`.

```bash
sbatch submissions/KyleFan2007/check_cluster.sh
```

Alternatively, inside an allocated GPU shell with the modules from `modules.txt` loaded, run these commands from the repository root.

```bash
dir=submissions/KyleFan2007
python3 eval.py --solution "$dir/solution.py" --suite public --trials 5
python3 "$dir/lf_verify.py" --stress --seed 192741
python3 "$dir/lf_verify.py" --stress --seed 192741 --double-grid
python3 "$dir/lf_verify.py" --stress --seed 192741 --fp64
```

The evaluator runs `build.sh` before importing the solver. The standalone verifier checks public references, small legacy cases, cancellation, collisions, odd shapes and NumPy comparisons. Its optional stress test reads representative sizes from the public story in the repository. It uses fresh synthetic inputs, checks both outputs against PyTorch FP64 and reports the median of three sums after a separate warmup. Neither the verifier nor the story data are imported by the solver. The `--double-grid` control keeps mixed attention and compressed transfers while forcing FP64 stencil arithmetic. The `--fp64` control disables mixed attention, compressed grid transfers and approximate reaction evaluation. It uses this revision's native code, so it differs from the previous PyTorch implementation.

## AI assistance

ChatGPT and Codex assisted with design, implementation, numerical modeling, edge-case checks and documentation.
