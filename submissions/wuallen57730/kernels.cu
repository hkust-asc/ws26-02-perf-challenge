// LegacyFlow CUDA kernels (FP64 throughout, V100 sm_70).
// Built into libkernels.so by build.sh and loaded from solution.py with ctypes.
// Every entry point takes a cudaStream_t (a torch stream) and only enqueues work.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define EXPORT extern "C" __attribute__((visibility("default")))

// Launch errors are recorded per host thread; solution.py calls this once per solve().
EXPORT int lf_last_error() { return (int)cudaGetLastError(); }

// ===========================================================================
// 1. Stencil. Same expression order as legacy_sim.py:
//   lap = up + down + left + right - 4c ; rhs = 0.2 lap - 0.1 tanh(c) + 0.05 sin(c)
//   next = c + dt * rhs
// ===========================================================================
__device__ __forceinline__ double cell_update(double c, double up, double dn, double lf,
                                              double rt, double dt) {
    double lap = up + dn + lf + rt - 4.0 * c;
    double rhs = 0.2 * lap - 0.1 * tanh(c) + 0.05 * sin(c);
    return c + dt * rhs;
}

// One step per launch over the whole grid. Block = 32 x 8 threads; each thread walks RPT rows
// of one column, keeping up/center/down in registers; left/right come through L1 (__ldg).
template <int RPT>
__global__ void __launch_bounds__(256) stencil_step_kernel(const double* __restrict__ in,
                                                           double* __restrict__ out, int H,
                                                           int W, double dt) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * RPT;
    if (x >= W || y0 >= H) return;
    int xl = (x == 0) ? W - 1 : x - 1;
    int xr = (x == W - 1) ? 0 : x + 1;
    int ym = (y0 == 0) ? H - 1 : y0 - 1;
    double up = __ldg(in + (size_t)ym * W + x);
    double c = __ldg(in + (size_t)y0 * W + x);
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
        int y = y0 + r;
        if (y >= H) break;
        int yp = (y == H - 1) ? 0 : y + 1;
        const double* row = in + (size_t)y * W;
        double dn = __ldg(in + (size_t)yp * W + x);
        double lf = __ldg(row + xl);
        double rt = __ldg(row + xr);
        out[(size_t)y * W + x] = cell_update(c, up, dn, lf, rt, dt);
        up = c;
        c = dn;
    }
}

// Runs `steps` steps ping-ponging between a and b. Returns 0 if the result is in a, 1 if in b.
EXPORT int lf_stencil(double* a, double* b, int H, int W, int steps, double dt, cudaStream_t st) {
    constexpr int RPT = 8;
    dim3 blk(32, 8);
    dim3 grd((W + 31) / 32, (H + 8 * RPT - 1) / (8 * RPT));
    int which = 0;
    double* src = a;
    double* dst = b;
    for (int s = 0; s < steps; ++s) {
        stencil_step_kernel<RPT><<<grd, blk, 0, st>>>(src, dst, H, W, dt);
        double* t = src; src = dst; dst = t;
        which ^= 1;
    }
    return which;
}

// ---------------------------------------------------------------------------
// Time-skewed row bands, used to overlap H2D / stencil / D2H without redundant work.
// Rows are split into bands [b0, b0+h). Two full-grid ping-pong buffers G0 (input after the
// scatter) and G1; step s reads G[(s-1)&1] and writes G[s&1].
//   T0 (band 0 minus a triangle): step s computes rows [s, h - s)           -> needs input [0, h)
//   P_b (b >= 1, parallelogram):  step s computes rows [b0 - s, b0 + h - s) -> needs input < b0+h
//   R0 (the triangle, done last): step s computes rows [-s, s) (mod H)
// Each tile only reads values produced earlier by itself or by the previous tile, and those rows
// are not overwritten before they are read (requires every band h >= 2S + 2). Every cell is
// computed once, with the same expression and inputs as the full-grid loop, so the result is
// bitwise identical. Final rows: T0 -> [S, h-S), P_b -> [b0-S, b0+h-S), R0 -> [-S, S).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) range_step_kernel(const double* __restrict__ in,
                                                         double* __restrict__ out, int H, int W,
                                                         int lo, int n, double dt) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || i >= n) return;
    int xl = (x == 0) ? W - 1 : x - 1;
    int xr = (x == W - 1) ? 0 : x + 1;
    int y = lo + i;
    y %= H; if (y < 0) y += H;
    int ym = (y == 0) ? H - 1 : y - 1;
    int yp = (y == H - 1) ? 0 : y + 1;
    const double* row = in + (size_t)y * W;
    out[(size_t)y * W + x] = cell_update(__ldg(row + x), __ldg(in + (size_t)ym * W + x),
                                         __ldg(in + (size_t)yp * W + x), __ldg(row + xl),
                                         __ldg(row + xr), dt);
}

// kind: 0 = T0, 1 = P_b, 2 = R0 (see above).
EXPORT void lf_tile(double* G0, double* G1, int H, int W, int kind, int b0, int h, int S,
                    double dt, cudaStream_t st) {
    dim3 blk(32, 8);
    for (int s = 1; s <= S; ++s) {
        int lo, n;
        if (kind == 0) { lo = s; n = h - 2 * s; }
        else if (kind == 1) { lo = b0 - s; n = h; }
        else { lo = -s; n = 2 * s; }
        if (n <= 0) continue;
        const double* in = ((s - 1) & 1) ? G1 : G0;
        double* out = (s & 1) ? G1 : G0;
        dim3 grd((W + 31) / 32, (n + 7) / 8);
        range_step_kernel<<<grd, blk, 0, st>>>(in, out, H, W, lo, n, dt);
    }
}

// ===========================================================================
// 2. Scatter-add: duplicates all accumulate (native FP64 atomicAdd on sm_60+).
//    The order of the atomic additions is not fixed; the rounding difference is ~1e-16 relative.
// ===========================================================================
__global__ void scatter_kernel(double* __restrict__ grid, const int64_t* __restrict__ coords,
                               const double* __restrict__ energy, int N, int W) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int64_t r = coords[2 * i], c = coords[2 * i + 1];
        atomicAdd(grid + r * W + c, energy[i]);
    }
}
EXPORT void lf_scatter(double* grid, const int64_t* coords, const double* energy, int N, int W,
                       cudaStream_t st) {
    if (N <= 0) return;
    scatter_kernel<<<(N + 255) / 256, 256, 0, st>>>(grid, coords, energy, N, W);
}

// Same, but only particles whose row is in [r0, r1) (one band of the pipeline).
__global__ void scatter_rows_kernel(double* __restrict__ grid, const int64_t* __restrict__ coords,
                                    const double* __restrict__ energy, int N, int W, int r0,
                                    int r1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int64_t r = coords[2 * i], c = coords[2 * i + 1];
        if (r >= r0 && r < r1) atomicAdd(grid + r * W + c, energy[i]);
    }
}
EXPORT void lf_scatter_rows(double* grid, const int64_t* coords, const double* energy, int N,
                            int W, int r0, int r1, cudaStream_t st) {
    if (N <= 0) return;
    scatter_rows_kernel<<<(N + 255) / 256, 256, 0, st>>>(grid, coords, energy, N, W, r0, r1);
}

// ===========================================================================
// 3. Attention energy.
// Score scaling: every path gets RAW scores v_ij = T_i . P_j with T = P M (1/sqrt(D) is NOT
// folded into T) and turns each one into s_ij = v_ij / sqrtD with an IEEE division, exactly like
// legacy_sim (acc / sqrt(D)). Whenever the raw dot products are exact (e.g. integer inputs),
// s_ij is then bitwise equal to the reference and exact ties stay exact ties. Folding the scale
// into T first would round T and break such ties (by ~1e-4 at scores ~1e11).
// ===========================================================================

// The division is done as q0 = v * rinv, q = fma(fma(-q0, sqrtD, v), rinv, q0) with
// rinv = RN(1/sqrtD) from the host: the residual fma(-q0, sqrtD, v) is exact and q0 is within
// 1 ulp, so by Markstein's theorem q is the correctly rounded v / sqrtD -- 1 MUL + 2 FMA instead
// of a full IEEE division. The theorem needs the residual not to underflow, so magnitudes outside
// [2^-900, 2^1000] (never reached by realistic scores) use the IEEE division. Checked bitwise
// against __ddiv_rn for D = 1..256 on ~25M values per D, including random bit patterns.
__device__ __forceinline__ double div_sqrtd(double v, double sqrtD, double rinv) {
    double a = fabs(v);
    if (!(a > 0x1p-900 && a < 0x1p1000)) return __ddiv_rn(v, sqrtD);   // also 0, inf, NaN
    double q0 = v * rinv;
    return fma(fma(-q0, sqrtD, v), rinv, q0);
}

// ---- 3a. Softmax numerator in place (cuBLAS path):
//   S[r, :] <- exp(S[r, :] / sqrtD - max_j S[r, j] / sqrtD),  l[r] = sum.  One block per row.
// Division by a positive number is monotone, so (max v) / sqrtD is the max of the scaled scores.
__device__ __forceinline__ double block_reduce_max(double v, double* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffffu, v, o));
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) red[w] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    v = (threadIdx.x < nw) ? red[threadIdx.x] : -INFINITY;
    if (w == 0)
        for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (threadIdx.x == 0) red[32] = v;
    __syncthreads();
    v = red[32];
    __syncthreads();
    return v;
}
__device__ __forceinline__ double block_reduce_sum(double v, double* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) red[w] = v;
    __syncthreads();
    int nw = blockDim.x >> 5;
    v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.0;
    if (w == 0)
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) red[32] = v;
    __syncthreads();
    v = red[32];
    __syncthreads();
    return v;
}

// VPT values per thread stay in registers (row read once, written once). MAXT is the launch
// bound: the VPT = 16 instance needs ~89 registers, too many for 1024 threads, so the 1024-thread
// launch uses an instance compiled for 1024 threads (<= 64 registers, small spill).
template <int VPT, int MAXT>
__global__ void __launch_bounds__(MAXT) softmax_reg_kernel(double* __restrict__ S,
                                                           double* __restrict__ lsum, int N,
                                                           double sqrtD, double rinv) {
    __shared__ double red[33];
    double* row = S + (size_t)blockIdx.x * N;
    double v[VPT];
    double m = -INFINITY;
#pragma unroll
    for (int k = 0; k < VPT; ++k) {
        int j = threadIdx.x + k * blockDim.x;
        v[k] = (j < N) ? row[j] : -INFINITY;
        m = fmax(m, v[k]);
    }
    m = div_sqrtd(block_reduce_max(m, red), sqrtD, rinv);
    double s = 0.0;
#pragma unroll
    for (int k = 0; k < VPT; ++k) {
        int j = threadIdx.x + k * blockDim.x;
        double e = (j < N) ? exp(div_sqrtd(v[k], sqrtD, rinv) - m) : 0.0;
        s += e;
        if (j < N) row[j] = e;
    }
    s = block_reduce_sum(s, red);
    if (threadIdx.x == 0) lsum[blockIdx.x] = s;
}

// Very long rows (N > 16384): max pass, then exp/write/sum pass.
__global__ void softmax_2pass_kernel(double* __restrict__ S, double* __restrict__ lsum, int N,
                                     double sqrtD, double rinv) {
    __shared__ double red[33];
    double* row = S + (size_t)blockIdx.x * N;
    double m = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) m = fmax(m, row[j]);
    m = div_sqrtd(block_reduce_max(m, red), sqrtD, rinv);
    double s = 0.0;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        double e = exp(div_sqrtd(row[j], sqrtD, rinv) - m);
        row[j] = e;
        s += e;
    }
    s = block_reduce_sum(s, red);
    if (threadIdx.x == 0) lsum[blockIdx.x] = s;
}

EXPORT void lf_softmax_rows(double* S, double* lsum, int rows, int N, double sqrtD, double rinv,
                            cudaStream_t st) {
    if (rows <= 0 || N <= 0) return;
    // threads chosen so that VPT = ceil(N / threads) is a small power of two (<= 16)
    int threads = 256;
    if (N > 256 * 16) threads = 512;
    if (N > 512 * 16) threads = 1024;
    int vpt = (N + threads - 1) / threads;
    if (threads == 1024) {     // N > 8192, so vpt >= 9
        if (vpt <= 16) softmax_reg_kernel<16, 1024><<<rows, threads, 0, st>>>(S, lsum, N, sqrtD, rinv);
        else softmax_2pass_kernel<<<rows, 1024, 0, st>>>(S, lsum, N, sqrtD, rinv);
        return;
    }
    if (vpt <= 1) softmax_reg_kernel<1, 512><<<rows, threads, 0, st>>>(S, lsum, N, sqrtD, rinv);
    else if (vpt <= 2) softmax_reg_kernel<2, 512><<<rows, threads, 0, st>>>(S, lsum, N, sqrtD, rinv);
    else if (vpt <= 4) softmax_reg_kernel<4, 512><<<rows, threads, 0, st>>>(S, lsum, N, sqrtD, rinv);
    else if (vpt <= 8) softmax_reg_kernel<8, 512><<<rows, threads, 0, st>>>(S, lsum, N, sqrtD, rinv);
    else softmax_reg_kernel<16, 512><<<rows, threads, 0, st>>>(S, lsum, N, sqrtD, rinv);
}

// energy[r] = sum_d (U[r,d] / l[r])^2  (U is the unnormalised E P). One warp per row.
__global__ void energy_kernel(const double* __restrict__ U, const double* __restrict__ lsum,
                              double* __restrict__ energy, int rows, int D) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    double inv = 1.0 / lsum[warp];
    double s = 0.0;
    for (int d = lane; d < D; d += 32) {
        double u = U[(size_t)warp * D + d] * inv;
        s += u * u;
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) energy[warp] = s;
}
EXPORT void lf_energy(const double* U, const double* lsum, double* energy, int rows, int D,
                      cudaStream_t st) {
    if (rows <= 0) return;
    int threads = 256;
    int blocks = (rows * 32 + threads - 1) / threads;
    energy_kernel<<<blocks, threads, 0, st>>>(U, lsum, energy, rows, D);
}

// ---- 3b. Fused attention for D <= 16 (no N x N matrix in memory).
//   s_ij = (T_i . P_j) / sqrtD,  p_ij = exp(s_ij - m_i)
//   O_i = sum_j p_ij P_j,  l_i = sum_j p_ij,  energy_i = sum_d (O_id / l_i)^2
// m_i is a shift with m_i >= max_j s_ij (up to rounding) and m_i - max_j s_ij <= ~600. Softmax
// is shift-invariant; the host computes the Cauchy-Schwarz bound m_i = |T_i| max_j |P_j| / sqrtD,
// checks it against the diagonal s_ii (a lower bound of the row max) and falls back to the
// exact-max cuBLAS path if the gap is too large. s_ij - m_i is one correctly rounded subtraction,
// so its error is relative to the (<= 600) difference, not to the size of the scores.
// Inputs are zero padded to 16 columns (exact). Keys/queries beyond N are masked.
__device__ __forceinline__ double exp_neg(double x) {
    // exp(x) for x <= ~0, relative error ~1e-15; returns 0 below -700.
    const double MAGIC = 6755399441055744.0;    // 1.5 * 2^52: round-to-integer trick
    double xc = fmax(x, -700.0);
    double kt = fma(xc, 1.4426950408889634, MAGIC);
    int k = __double2loint(kt);
    double kd = kt - MAGIC;
    double r = fma(kd, -6.93147180559945286e-01, xc);   // r = x - k ln2 (two-part ln2)
    r = fma(kd, -2.31904681384629956e-17, r);
    double p = 2.50521083854417188e-08;          // Taylor series of e^r up to r^11, |r| <= 0.35
    p = fma(p, r, 2.75573192239858907e-07);
    p = fma(p, r, 2.75573192239858883e-06);
    p = fma(p, r, 2.48015873015873016e-05);
    p = fma(p, r, 1.98412698412698413e-04);
    p = fma(p, r, 1.38888888888888894e-03);
    p = fma(p, r, 8.33333333333333322e-03);
    p = fma(p, r, 4.16666666666666644e-02);
    p = fma(p, r, 1.66666666666666657e-01);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    double e = __hiloint2double(__double2hiint(p) + (k << 20), __double2loint(p));   // * 2^k
    return (x > -700.0) ? e : 0.0;
}

// 256 threads = 32 row groups x 8 key lanes. One query row per row group; the 8 lanes of a row
// split each 64-key tile (8 keys each). K = V = P, so one shared-memory key row serves both the
// score and the accumulation. Partial O / l are reduced over the 8 lanes at the end.
__global__ void __launch_bounds__(256, 2) attn_fused16_kernel(const double* __restrict__ T,
                                                              const double* __restrict__ K,
                                                              const double* __restrict__ m,
                                                              double* __restrict__ energy, int N,
                                                              double sqrtD, double rinv) {
    constexpr int DP = 16, KL = 8, KPT = 8, NT = 256, BM = NT / KL, BN = KL * KPT;
    constexpr int KS = DP + 2;                    // padded row stride (doubles), 16B aligned
    constexpr int CH = 8;                         // d-chunk of the key row held in registers
    __shared__ __align__(16) double Ks[BN * KS];
    const int tid = threadIdx.x;
    const int kl = tid % KL, rg = tid / KL;
    const int row = blockIdx.x * BM + rg;
    const bool rvalid = row < N;
    const int rowc = rvalid ? row : 0;

    double q[DP];
#pragma unroll
    for (int d = 0; d < DP; d += 2) {
        double2 t = *reinterpret_cast<const double2*>(T + (size_t)rowc * DP + d);
        q[d] = t.x; q[d + 1] = t.y;
    }
    const double mi = rvalid ? m[row] : 0.0;
    double acc[DP];
#pragma unroll
    for (int d = 0; d < DP; ++d) acc[d] = 0.0;
    double l = 0.0;

    for (int j0 = 0; j0 < N; j0 += BN) {
        __syncthreads();
        for (int i = tid; i < BN * DP / 2; i += NT) {
            int j = i / (DP / 2), d = 2 * (i - j * (DP / 2));
            int gj = j0 + j;
            double2 t = (gj < N) ? *reinterpret_cast<const double2*>(K + (size_t)gj * DP + d)
                                 : make_double2(0.0, 0.0);
            *reinterpret_cast<double2*>(Ks + j * KS + d) = t;
        }
        __syncthreads();
        const int nb = min(KPT, (N - j0 - kl + KL - 1) / KL);   // keys of this lane in range
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            const double* kr = Ks + (b * KL + kl) * KS;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#pragma unroll
            for (int d0 = 0; d0 < DP; d0 += CH) {
                double k[CH];
#pragma unroll
                for (int d = 0; d < CH; d += 2) {
                    double2 t = *reinterpret_cast<const double2*>(kr + d0 + d);
                    k[d] = t.x; k[d + 1] = t.y;
                }
#pragma unroll
                for (int d = 0; d < CH; d += 4) {
                    s0 = fma(q[d0 + d], k[d], s0);
                    s1 = fma(q[d0 + d + 1], k[d + 1], s1);
                    s2 = fma(q[d0 + d + 2], k[d + 2], s2);
                    s3 = fma(q[d0 + d + 3], k[d + 3], s3);
                }
            }
            double p = exp_neg(div_sqrtd((s0 + s1) + (s2 + s3), sqrtD, rinv) - mi);
            l += p;
#pragma unroll
            for (int d = 0; d < DP; d += 2) {    // re-read the key row (keeps registers low)
                double2 t = *reinterpret_cast<const double2*>(kr + d);
                acc[d] = fma(p, t.x, acc[d]);
                acc[d + 1] = fma(p, t.y, acc[d + 1]);
            }
        }
    }
#pragma unroll
    for (int o = KL / 2; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    const double inv = 1.0 / l;
    double e = 0.0;
#pragma unroll
    for (int d = 0; d < DP; ++d) {
        double v = acc[d];
#pragma unroll
        for (int o = KL / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        double u = v * inv;
        e = fma(u, u, e);
    }
    if (kl == 0 && rvalid) energy[row] = e;
}

// T, K: (N, 16) row-major, zero padded, 16B aligned. m: (N,) shifts (already divided by sqrtD).
EXPORT void lf_attn_fused16(const double* T, const double* K, const double* m, double* energy,
                            int N, double sqrtD, double rinv, cudaStream_t st) {
    if (N <= 0) return;
    attn_fused16_kernel<<<(N + 31) / 32, 256, 0, st>>>(T, K, m, energy, N, sqrtD, rinv);
}

// ---- 3c. Flash-style attention for 16 < D <= 32: online softmax with the exact running row
// max (no shift bound needed); never builds the N x N matrix.
// Block = BM query rows, loops over BN-key tiles. 256 threads as a 16 x 16 grid; the score
// micro-tile (BM/16 x BN/16) and the U micro-tile (BM/16 x DMAX/16) live in registers. Columns
// d >= D are zero-filled in shared memory (exact).
template <int DMAX, int BM, int BN>
__global__ void __launch_bounds__(256) attn_flash_kernel(const double* __restrict__ T,
                                                         const double* __restrict__ P,
                                                         double* __restrict__ energy, int N,
                                                         int D, double sqrtD, double rinv) {
    constexpr int NT = 256;
    constexpr int TM = BM / 16, TN = BN / 16, TD = DMAX / 16;
    extern __shared__ double sm[];
    double* sQ = sm;                          // BM x (DMAX+1)
    double* sK = sQ + BM * (DMAX + 1);        // BN x (DMAX+1)
    double* sS = sK + BN * (DMAX + 1);        // BM x (BN+1)
    double* sScale = sS + BM * (BN + 1);      // BM
    const int tid = threadIdx.x;
    const int tx = tid % 16, ty = tid / 16;
    const int i0 = blockIdx.x * BM;
    for (int idx = tid; idx < BM * DMAX; idx += NT) {
        int r = idx / DMAX, d = idx % DMAX;
        sQ[r * (DMAX + 1) + d] = (i0 + r < N && d < D) ? T[(size_t)(i0 + r) * D + d] : 0.0;
    }
    double u[TM][TD];
#pragma unroll
    for (int a = 0; a < TM; ++a)
#pragma unroll
        for (int b = 0; b < TD; ++b) u[a][b] = 0.0;
    constexpr int TPR = NT / BM;              // threads that share one row's statistics
    const int sr = tid / TPR, sq = tid % TPR;
    double rmax = -INFINITY, rl = 0.0;
    for (int j0 = 0; j0 < N; j0 += BN) {
        __syncthreads();
        for (int idx = tid; idx < BN * DMAX; idx += NT) {
            int r = idx / DMAX, d = idx % DMAX;
            sK[r * (DMAX + 1) + d] = (j0 + r < N && d < D) ? P[(size_t)(j0 + r) * D + d] : 0.0;
        }
        __syncthreads();
        double acc[TM][TN];
#pragma unroll
        for (int a = 0; a < TM; ++a)
#pragma unroll
            for (int b = 0; b < TN; ++b) acc[a][b] = 0.0;
        for (int d = 0; d < D; ++d) {
            double qa[TM], kb[TN];
#pragma unroll
            for (int a = 0; a < TM; ++a) qa[a] = sQ[(ty + 16 * a) * (DMAX + 1) + d];
#pragma unroll
            for (int b = 0; b < TN; ++b) kb[b] = sK[(tx + 16 * b) * (DMAX + 1) + d];
#pragma unroll
            for (int a = 0; a < TM; ++a)
#pragma unroll
                for (int b = 0; b < TN; ++b) acc[a][b] = fma(qa[a], kb[b], acc[a][b]);
        }
#pragma unroll
        for (int a = 0; a < TM; ++a)
#pragma unroll
            for (int b = 0; b < TN; ++b) {
                int col = tx + 16 * b;
                sS[(ty + 16 * a) * (BN + 1) + col] = (j0 + col < N) ? div_sqrtd(acc[a][b], sqrtD, rinv)
                                                                     : -INFINITY;
            }
        __syncthreads();
        {
            double mt = -INFINITY;
            for (int c = sq; c < BN; c += TPR) mt = fmax(mt, sS[sr * (BN + 1) + c]);
#pragma unroll
            for (int o = TPR / 2; o; o >>= 1) mt = fmax(mt, __shfl_xor_sync(0xffffffff, mt, o));
            double mnew = fmax(rmax, mt);
            double s = 0.0;
            for (int c = sq; c < BN; c += TPR) {
                double e = exp(sS[sr * (BN + 1) + c] - mnew);
                sS[sr * (BN + 1) + c] = e;
                s += e;
            }
#pragma unroll
            for (int o = TPR / 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
            double sc = exp(rmax - mnew);   // rmax = -inf on the first tile -> 0
            rl = rl * sc + s;
            rmax = mnew;
            if (sq == 0) sScale[sr] = sc;
        }
        __syncthreads();
#pragma unroll
        for (int a = 0; a < TM; ++a) {
            double sc = sScale[ty + 16 * a];
#pragma unroll
            for (int b = 0; b < TD; ++b) u[a][b] *= sc;
        }
        for (int c = 0; c < BN; ++c) {
            double pa[TM], kd[TD];
#pragma unroll
            for (int a = 0; a < TM; ++a) pa[a] = sS[(ty + 16 * a) * (BN + 1) + c];
#pragma unroll
            for (int b = 0; b < TD; ++b) kd[b] = sK[c * (DMAX + 1) + tx + 16 * b];
#pragma unroll
            for (int a = 0; a < TM; ++a)
#pragma unroll
                for (int b = 0; b < TD; ++b) u[a][b] = fma(pa[a], kd[b], u[a][b]);
        }
    }
    __syncthreads();
    if (sq == 0) sScale[sr] = 1.0 / rl;
    __syncthreads();
#pragma unroll
    for (int a = 0; a < TM; ++a) {
        double inv = sScale[ty + 16 * a];
        double e = 0.0;
#pragma unroll
        for (int b = 0; b < TD; ++b) {
            if (tx + 16 * b < D) { double v = u[a][b] * inv; e = fma(v, v, e); }
        }
#pragma unroll
        for (int o = 8; o; o >>= 1) e += __shfl_xor_sync(0xffffffff, e, o);
        if (tx == 0 && i0 + ty + 16 * a < N) energy[i0 + ty + 16 * a] = e;
    }
}

// T, P: (N, D) row-major contiguous, 16 < D <= 32. Returns 0 on success, -1 if D unsupported.
EXPORT int lf_attn_flash32(const double* T, const double* P, double* e, int N, int D,
                           double sqrtD, double rinv, cudaStream_t st) {
    if (N <= 0) return 0;
    if (D > 32) return -1;
    constexpr int DMAX = 32, BM = 32, BN = 64;
    // 5280 doubles = 41.3 KB, below the 48 KB default dynamic shared memory limit
    constexpr size_t smem =
        sizeof(double) * (BM * (DMAX + 1) + BN * (DMAX + 1) + BM * (BN + 1) + BM);
    attn_flash_kernel<DMAX, BM, BN><<<(N + BM - 1) / BM, 256, smem, st>>>(T, P, e, N, D, sqrtD, rinv);
    return 0;
}
