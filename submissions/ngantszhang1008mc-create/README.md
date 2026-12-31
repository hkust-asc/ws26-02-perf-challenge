# LegacyFlow on one V100

`solution.py` returns two host NumPy arrays of type `float64`. On the cluster, `build.sh` builds a CUDA 12.4 library for Volta (`sm_70`). It uses cuBLAS, CUDA kernels and host-side packing. A CBLAS or Apple Accelerate build remains available for local checks without CUDA.

## Algorithm

1. Compute $Q=PM/\sqrt D$. Applying this product before multiplying by $P^\top$ reduces the work in the score calculation from $O(N^2D^2)$ to $O(ND^2+N^2D)$. The metric need not be symmetric.
2. For larger eligible problems, stream the scores through a warp-level matrix kernel. Order keys by squared norm within small groups and place equal ranks together. This helps the running maximum rise early. Keep the query and output order unchanged. If the initial grid has at most one block per multiprocessor, split alternating 32-key tiles between blocks and combine their partial sums. Scores close to the running peak go into a bitmap. Accumulate the remaining softmax mass and weighted vector with Volta matrix operations.
3. Recompute the marked dot products in double precision against fixed-point features. Convert the light and refined sums to a common exponential scale before forming the squared norm. The refined weights use a hardware FP32 exponential. A weak maximum, an overestimate of the peak or an overfull list causes a full row evaluation.
4. Sum energy at every occupied site and apply synchronous periodic five-point updates. A warp holds two adjacent columns per lane, exchanges outer neighbours with shuffles and writes only the valid interior after several updates. A small host queue lets producers pack contiguous chunks while the calling thread submits transfers and launches each strip once its halo is ready. Strip uploads, computation and downloads overlap on separate streams.
5. For highly concentrated sources, evolve the background concurrently with attention. Reconstruct neighbourhoods from the original input, including every nearby deposit. Step the patches explicitly and replace their interiors. This retains the nonlinear interaction between nearby sources.

CUDA Graphs reuse the kernel schedule when the shape, step count, increment, buffer addresses and update mode agree. The strips are initialized and their safety checks run on every replay.

## Numerical choices

**Scores.** For $h=\mathrm{half}(x)$, residual $r=x-h$, and $z=x/8+8r$, the identity
$$
\frac{64}{65}(h_xh_y+z_xz_y)=xy+64r_xr_y
$$
holds before the second conversion to half. The kernel folds the scale into one operand. Two matrix products cancel the first-order rounding terms, leaving residual and accumulation errors. The screening pass visits every key, including the particle itself. The weighted sum for small contributions uses the first FP16 approximation of each key.

**Transfers and storage.** The mixed path range-checks values as it packs them into signed fixed point, with 28 fractional bits for features and 22 for the initial field. A slow link may use a 24-bit final field codec with one sign bit, six exponent bits and 17 fraction bits. The direct path downloads doubles. A Python finalizer attached to the underlying buffer prevents reuse while a view survives. Reused storage is overwritten, and every call recomputes both outputs from the supplied inputs.

**Long sweeps.** A short sequence of explicit stages approximates groups of *discrete Euler updates*. With $F$ the full spatial right-hand side, each stage adds
$\alpha\Delta_{\mathrm{prev}}+\beta\,dt\,F(y)+\gamma(y_0-y)$.
The coefficients were fitted offline using an expansion of grouped Euler steps and truncation errors on synthetic profiles, including waves, edges and localized impulses. Sharp peaks use ordinary updates first. A strip exceeding the amplitude or curvature limits at the switch is replayed with the full step count. The finite halo and shorter sequence have been tested numerically. Neither has a worst-case end-to-end accuracy guarantee.

**Correlated features.** An adjacent-pair check misses two almost orthogonal directions that alternate down the array. For each panel I compute $G=P^\top P$ and compare $\|G\|_F^2/(\mathrm{tr}\,G)^2$ with a threshold based on panel size and feature width. This measures concentration across all pairs in the panel. A large ratio triggers the double-precision path. The threshold is empirical.

**Fallbacks.** Small fields, zero steps, zero `dt`, out-of-range input, strongly correlated keys and other rejected cases can use the FP64 path. It computes tiled scores with cuBLAS and can restore the reference summation order for significant entries when cancellation threatens accuracy. Large tied rows can make this expensive. A useful failure case has one winner and many almost identical light keys. Their rounding errors can have the same sign. Another is a negative initial field cancelling the energy of several particles. Checking only the energies misses errors at these nearly zero cells.

## Reproduction

Run in a one-GPU allocation with four vCPUs and 8 GiB of RAM from the repository root.

```bash
module load python/3.12-sci cuda/12.4
python3 eval.py --solution submissions/ngantszhang1008mc-create/solution.py --suite public --trials 5
```

## Public results

All four public cases passed on a Tesla V100 PCIe 32 GB (×4 link). Each check covers the complete grid and energy array. The public cases use the double-precision path. Larger synthetic cases exercise mixed precision.

| Public case | Max absolute error | Max relative error |
|---|---:|---:|
| smoke | 2.32e-12 | 1.50e-11 |
| public_small | 5.20e-12 | 4.91e-9 |
| public_medium | 7.52e-12 | 4.99e-8 |
| public_bench | 1.26e-11 | 4.18e-8 |

The five fresh `public_bench` times after a separate warmup were 5.68, 1.93, 1.97, 1.95 and 1.94 ms. The median was **1.95 ms**. Both arrays also passed `--verify-hack` on the supplied single-site example.

For an independent comparison I generated new inputs with the public generator, using the Broad sizes described in [PR #10](https://github.com/hkust-asc/ws26-02-perf-challenge/pull/10). In 15 rounds after warmup on this ×4 link, the median of the three-call totals fell from 63.44 ms for my earlier FP64 build (`d75abe2`) to **17.40 ms**. Every result was compared with that build outside the timer. This experiment measures a synthetic suite. The official score depends on the judge's inputs and hardware.

The same build passed 139 additional checks, 48 storage-reuse checks and 745 stress cases on the V100, including alternating coherent rows, neighbouring sites across a periodic edge, zero crossings, small odd shapes and high-contrast backgrounds. These are local development tests. The worst grid element in those 745 tests used 89.96% of its allowed error.

## Credits

I used OpenAI Codex for implementation, analysis, testing and documentation, and consulted Gemini Neon XHigh through agy about numerical checks and CUDA scheduling. The [public performance review in PR #10](https://github.com/hkust-asc/ws26-02-perf-challenge/pull/10) informed the compensated score representation, score screening and choice of comparison workloads. The CUDA implementation was checked against the earlier FP64 submission. The warp register mapping follows NVIDIA's [PTX ISA reference](https://docs.nvidia.com/cuda/archive/12.4.1/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-884-f16).
