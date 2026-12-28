// Attention energy on V100 Tensor Cores with a per-row error bound (D <= 128, large N).
//   s_ij = T_i . P_j / sqrt(D),  T = P M,   energy_i = |sum_j w_ij P_j|^2 / (sum_j w_ij)^2,  w_ij = exp(s_ij - c_i)
// FP16 inputs hold 11 bits, so every vector is split: x = u (x1 + x2 + tiny), x1 integers, x2 the rest.
//   prep   : split T / sqrt(D) and P, and measure the split residuals of every row in FP64.
//   phase 1: x1.y1 only -> c_i ~ ln sum_j exp(s_ij) and a threshold for the row.
//   phase 2: coarse score x1.y1 + (x1 + x2).y2 + x2.y1 for every pair. Keys above the threshold (the
//            head, a few % of the keys but > 99.5 % of the weight) only set a bit in a mask; the others
//            (the tail) are summed right away: sum_j w_j P_j on Tensor Cores with w = w1 + w2 in FP16.
//   phase 3: the head pairs of the mask in FP64.
//   phase 4: energy, and a bound on its error from the measured residuals, tail weight and |U|.
// solution.py recomputes in FP64 every row whose bound is above the budget (energy_budget). The error
// of a tail key is multiplied by its small share of the weight: that is why FP16 pieces are enough.
//
// Derivation of the bound (gate_bound). Let ^ mark computed values, L = l_h + l_t the weight sum,
// U* the exact result. The head is exact up to FP64 rounding. For the tail,
//   U^ - U* = [ sum_t (w^_j - w_j)(P_j - U*) + (pooling error) ] / L^     (softmax is a weighted mean)
//   |w^_j - w_j| <= (e^{eps_ij} - 1) w^_j,  eps_ij <= eps_i h_j + post    (coarse_eps, post_eps)
// and with Cauchy-Schwarz over the tail, G = sum_t w^_j h_j^2 and V = sum_t w^_j |P_j - U|^2:
//   sum_t w^_j eps_ij |P_j - U| <= (eps_i sqrt(G) + post sqrt(l_t)) sqrt(V).
// G and l_t are accumulated with the weights; V <= max|P|^2 G - 2 U.(sum_t w P) + |U|^2 l_t. Then
// d >= |U^ - U*| gives |energy^ - energy*| <= d (2 |U^| + d).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#define EXPORT extern "C" __attribute__((visibility("default")))

// D fragment of mma.m8n8k4 (.f32): element i of lane l is row (l&1)+(i&2)+4*(l>>4), column
// (i&4)+(l&2)+(i&1) of the 8x8 tile of the lane's group ((l>>2)&3). A.row: lane holds row
// (l&3)+4*(l>>4), 4 contiguous k. B.col: column (l&3)+4*(l>>4), 4 contiguous k. B.row: k-row l&3,
// columns 4*(l>>4) .. +3.
__device__ __forceinline__ void mma_rc(float (&c)[8], uint2 a, uint2 b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%12,%13,%14,%15,%16,%17,%18,%19};"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]), "=f"(c[4]), "=f"(c[5]), "=f"(c[6]), "=f"(c[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));
}
__device__ __forceinline__ void mma_rr(float (&c)[8], uint2 a, uint2 b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%12,%13,%14,%15,%16,%17,%18,%19};"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]), "=f"(c[4]), "=f"(c[5]), "=f"(c[6]), "=f"(c[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]));
}
__device__ __forceinline__ unsigned hadd2u(unsigned a, unsigned b) {
    unsigned r;
    asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ float ex2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ double sum32(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

#define NST 7      // row statistics: |x|, u*a, u*b, u*|x1|, u*|x2|, u*|xp|, u
// ---- prep: row x (scaled) = u * (x1 + x2 + residual). x1: integers representable in fp16 (|x1| <= 4096,
// even above 2048) with |x1|_2 <= 4096 on each half of the columns, so that sum_d x1_d y1_d over a
// half is an integer <= 2^24 whatever the order: exact in FP32. x2: fp16, xp = fp16(x1 + x2). a = |x/u - x1 - x2|_2, b = |x/u - xp|_2.
// Layout of the fp16 arrays: [row >> 6][d >> 2][row & 63][d & 3].
__global__ void prep_kernel(const double* __restrict__ X, double scale, int N, int NP, int D, int DP,
                            half* __restrict__ X1, half* __restrict__ X2, float* __restrict__ unit,
                            double* __restrict__ st, double* __restrict__ pst) {
    __shared__ double red[8][NST + 1];
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;    // NP % 8 == 0
    double x[4], nh[2] = {0.0, 0.0};                         // squared norms of the two halves
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = l + 32 * k;
        x[k] = (row < N && d < D) ? X[(size_t)row * D + d] * scale : 0.0;
        nh[2 * d >= DP] += x[k] * x[k];
    }
    nh[0] = sum32(nh[0]); nh[1] = sum32(nh[1]);
    const double nx = sqrt(nh[0] + nh[1]);
    double u = sqrt(fmax(nh[0], nh[1])) / 4090.0;
    bool tiny = !(u >= 8.8817841970012523e-16);                 // 2^-50 (also NaN)
    float uf = tiny ? 1.0f : (float)u;
    uf = __int_as_float((__float_as_int(uf) + 0xfff) & ~0xfff);  // up to 12 significant bits
    if (tiny) uf = 1.0f;
    const double ui = 1.0 / (double)uf;
    double sa = 0.0, sb = 0.0, s1[2] = {0.0, 0.0}, s2 = 0.0, sp = 0.0;
    const size_t base = ((size_t)(row >> 6) * (DP >> 2)) << 6;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = l + 32 * k;
        if (d >= DP) continue;
        const double y = x[k] * ui;
        double r1 = tiny ? 0.0 : rint(y);
        half h1 = __float2half_rn((float)r1);
        const double v1 = __half2float(h1);
        float r = tiny ? 0.0f : (float)(y - v1);
        half h2 = __float2half_rn(r);
        if (!(fabsf(__half2float(h2)) >= 6.103515625e-5f)) h2 = __float2half_rn(0.0f);
        const unsigned hs = hadd2u((unsigned)__half_as_ushort(h1), (unsigned)__half_as_ushort(h2));
        const double v2 = __half2float(h2),
                     vp = __half2float(__ushort_as_half((unsigned short)(hs & 0xffff)));
        const double ra = (y - v1) - v2, rb = y - vp;
        sa += ra * ra; sb += rb * rb; s1[2 * d >= DP] += v1 * v1; s2 += v2 * v2; sp += vp * vp;
        const size_t ix = ((base + ((size_t)(d >> 2) << 6) + (row & 63)) << 2) + (d & 3);
        X1[ix] = h1;
        X2[ix] = h2;
    }
    sa = sqrt(sum32(sa)); sb = sqrt(sum32(sb)); s1[0] = sum32(s1[0]); s1[1] = sum32(s1[1]); s2 = sqrt(sum32(s2)); sp = sqrt(sum32(sp));
    if (l == 0) {
        const double ud = uf;
        double* s = st + (size_t)row * NST;
        const bool ok = isfinite(nx) && u < 1.125899906842624e15 && s1[0] <= 16777216.0 && s1[1] <= 16777216.0;
        const double bad = ok ? 0.0 : INFINITY;                  // the gate then rejects
        s[0] = nx; s[1] = ud * sa + bad; s[2] = ud * sb; s[3] = ud * sqrt(s1[0] + s1[1]); s[4] = ud * s2;
        s[5] = ud * sp; s[6] = (row < N) ? ud : 0.0;
        unit[row] = (row < N) ? uf : (pst ? NAN : 1.0f);         // NaN marks padded keys
        if (pst) {
            for (int i = 0; i < NST; ++i) red[row & 7][i] = s[i];
            red[row & 7][NST] = nx * nx / ((double)N * D);
        }
    }
    if (!pst) return;
    __syncthreads();
    if (threadIdx.x <= NST) {
        const int i = threadIdx.x;
        double v = red[0][i];
        bool nan = isnan(v);
        for (int r = 1; r < 8; ++r) { nan |= isnan(red[r][i]); v = i < NST ? fmax(v, red[r][i]) : v + red[r][i]; }
        if (nan) v = NAN;
        if (i == NST) atomicAdd(pst + NST, v);
        else atomicMax((unsigned long long*)pst + i, (unsigned long long)__double_as_longlong(fabs(v)));   // v >= 0
    }
}
// h_j^2: square of the largest ratio of the statistics of key j to the column maxima.
__global__ void keyh_kernel(const double* __restrict__ st, const double* __restrict__ pst, int NP,
                            float* __restrict__ gk) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= NP) return;
    const double* s = st + (size_t)j * NST;
    double h = 0.0;
    const int c[4] = {0, 1, 3, 4};
    for (int i = 0; i < 4; ++i) h = fmax(h, s[c[i]] / fmax(pst[c[i]], 1e-300));
    gk[j] = (float)(h * h * (1.0 + 1e-6));
}
EXPORT void lf_tc_prep(const double* T, const double* P, double rinv, int N, int NP, int D, int DP, void* T1,
                       void* T2, void* P1, void* P2, float* tu, float* pu, float* gk, double* stT, double* stP,
                       double* pst, cudaStream_t s) {
    cudaMemsetAsync(pst, 0, (NST + 1) * sizeof(double), s);
    prep_kernel<<<NP / 8, 256, 0, s>>>(T, rinv, N, NP, D, DP, (half*)T1, (half*)T2, tu, stT, nullptr);
    prep_kernel<<<NP / 8, 256, 0, s>>>(P, 1.0, N, NP, D, DP, (half*)P1, (half*)P2, pu, stP, pst);
    keyh_kernel<<<NP / 256, 256, 0, s>>>(stP, pst, NP, gk);
}

// pst[0..6]: column maxima of the key statistics, pst[7]: mean square of the elements of P.
// Bound on |computed coarse score - exact score| for row i against a key with h_j = 1; for key j it
// is multiplied by h_j <= 1, the largest ratio of its statistics to the column maxima (key_h).
//   x.y - (x1.y1 + xp.y2 + x2.y1) = x.(y - y1 - y2) + (x - x1 - x2).y1 + (x - xp).y2
// plus the accumulation error of the two inexact products. The PTX manual promises single precision
// for mma but no order or rounding mode. MMA_U is the error allowed per product: 6 x 2^-23 per mma
// (4 products and the accumulator each truncated when aligned, plus the final rounding), relative to
// the sum of absolute values. Largest value measured on a V100 with adversarial inputs: 3.75 x 2^-23.
#define MMA_U (1.5 * 1.1920929e-7)
__device__ __forceinline__ double coarse_eps(const double* s, const double* pst, int DP) {
    const double split = s[0] * pst[1] + s[1] * pst[3] + s[2] * pst[4];
    const double acc = 2.0 * DP * MMA_U * (s[5] * pst[4] + s[4] * pst[3]);
    return 1.001 * (split + acc);
}
// Same for the errors that do not scale with the key: FP32 score arithmetic and exp.
//   sum of the two exact halves: <= 1 unit; v = s - cref: two fma; exponent argument: one fma and
//   the rounded log2(e); ex2.approx <= 2 ulp. V: largest depth considered, k: scale exponent.
__device__ __forceinline__ double post_eps(const double* s, const double* pst, double V, double del, double k) {
    const double U = 1.1920929e-7;       // 2^-23
    const double G = s[5] * pst[4] + s[4] * pst[3];
    const double xm = fmax(fabs(k - 1.4426950408889634 * del), fabs(k - 1.4426950408889634 * V)) + 1.0;
    return s[6] * pst[6] + 0.5 * U * (2.0 * V + G) + 0.35 * U * xm + 1.5e-8 * V + 3.0 * U;
}
// tseg: key tiles per segment (one FP32 addition each).
// Pooling: |computed sum_j w_j P_j - exact| <= pool_eps * sum_j w_j h_j (2-norm), see gate_bound.
__device__ __forceinline__ double pool_eps(const double* pst, int tseg) {
    const double U = 1.1920929e-7;       // 2^-23
    return 1.001 * (pst[1] + 4.0 * U * pst[3] + 9.765625e-4 * pst[4]             // splits of P and w
                    + (64.0 * MMA_U + (tseg + 3) * 0.5 * U) * pst[3]    // main accumulator
                    + 128.0 * MMA_U * (pst[4] + 9.765625e-4 * pst[3]));              // cross accumulator
}

__device__ __forceinline__ void load16(void* dst, const void* src, int bytes) {
    const int n = bytes >> 4;
    uint4* d = (uint4*)dst;
    const uint4* s = (const uint4*)src;
    for (int i = threadIdx.x; i < n; i += blockDim.x) d[i] = s[i];
}

// Key tiles are prefetched: the loads of tile t + 1 are issued into registers while tile t is being
// computed and only stored to shared memory at the next tile boundary, which hides their latency.
template <int BYTES>
struct TileRegs {
    static constexpr int M = BYTES / 4096;                   // uint4 per thread (256 threads)
    uint4 v[M];
    __device__ __forceinline__ void load(const char* src) {
#pragma unroll
        for (int i = 0; i < M; ++i) v[i] = ((const uint4*)src)[threadIdx.x + i * 256];
    }
    __device__ __forceinline__ void store(void* dst) const {
#pragma unroll
        for (int i = 0; i < M; ++i) ((uint4*)dst)[threadIdx.x + i * 256] = v[i];
    }
};

// Every pairwise kernel runs on blocks (query block, key segment): block = seg * nq + query block,
// with the segment length chosen so that the number of blocks fills whole waves of the 80 SMs.
// ---- phase 1: from the leading product x1.y1 only, cseg[seg][i] ~ max_j s_ij and
// cseg[ns + seg][i] ~ sum_j exp(s_ij - c0_i) over the segment, c0_i = 4 standard deviations.
// 256 queries x 64 keys per tile, 256 threads.
template <int DP>
__global__ void __launch_bounds__(256) tc_max_kernel(
    const char* __restrict__ T1, const char* __restrict__ P1, const float* __restrict__ tu,
    const float* __restrict__ pu, const double* __restrict__ st, const double* __restrict__ pst, int N,
    int NP, int nq, int ns, int tseg, float* __restrict__ cseg) {
    extern __shared__ __align__(16) char smem[];
    constexpr int K4 = DP / 4, TB = 64 * DP * 2;           // bytes of a 64-row fp16 tile
    uint2* sT = (uint2*)smem;                               // [4][K4][64]
    uint2* sP = (uint2*)(smem + 4 * TB);                    // [K4][64]
    float* sU = (float*)(smem + 5 * TB);                    // [64]
    float* sM = sU + 64;                                    // [256]
    float* sL = sM + 256;                                   // [256]
    const int tid = threadIdx.x, l = tid & 31, w = tid >> 5, g = (l >> 2) & 3, hi = l >> 4;
    const int r8 = (l & 3) + 4 * hi, q8 = ((w & 1) * 4 + g) * 8, cg = w >> 1;
    const int qb = blockIdx.x % nq, seg = blockIdx.x / nq;
    load16(sT, T1 + (size_t)qb * 4 * TB, 4 * TB);
    float m[8], z[8], ku[8], c2[8];                          // rows of this lane: 4 tiles x 2
    const double sp = 1.4426950408889634 * 4.0 * sqrt(pst[7]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = qb * 256 + (i >> 1) * 64 + q8 + (l & 1) + (i & 1) * 2 + 4 * hi;
        m[i] = -INFINITY;
        z[i] = 0.0f;
        ku[i] = 1.44269502f * tu[r];
        c2[i] = -(float)(sp * st[(size_t)r * NST]);
    }
    const int KT = min((N + 63) >> 6, (seg + 1) * tseg);
    TileRegs<TB> r1;
    if (seg * tseg < KT) r1.load(P1 + (size_t)(seg * tseg) * TB);
    for (int t = seg * tseg; t < KT; ++t) {
        __syncthreads();
        r1.store(sP);
        if (t + 1 < KT) r1.load(P1 + (size_t)(t + 1) * TB);
        if (tid < 64) sU[tid] = t * 64 + tid < N ? pu[t * 64 + tid] : 0.0f;
        __syncthreads();
        float c[4][2][8];
#pragma unroll
        for (int i = 0; i < 64; ++i) c[i >> 4][(i >> 3) & 1][i & 7] = 0.0f;
#pragma unroll 2
        for (int k = 0; k < K4; ++k) {
            uint2 a[4], b[2];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sT[(i * K4 + k) * 64 + q8 + r8];
#pragma unroll
            for (int i = 0; i < 2; ++i) b[i] = sP[k * 64 + cg * 16 + 8 * i + r8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) mma_rc(c[i][j], a[i], b[j]);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int y = 0; y < 4; ++y) {
                const int col = (y & 2) * 2 + (l & 2) + (y & 1);
                const float u = sU[cg * 16 + 8 * j + col];
                const int e = (y & 2) * 2 + (y & 1);            // element index without the row bit
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int n = 2 * i + r;
                        const float x = fmaf(c[i][j][e + 2 * r], ku[n] * u, c2[n]);      // log2 scale
                        m[n] = fmaxf(m[n], x);
                        z[n] += ex2f(x);
                    }
                }
            }
    }
    // reduce over the 2 lanes and 4 warps that share a row
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m[i] = fmaxf(m[i], __shfl_xor_sync(0xffffffffu, m[i], 2));
        z[i] += __shfl_xor_sync(0xffffffffu, z[i], 2);
    }
    for (int v = 0; v < 4; ++v) {
        __syncthreads();
        if (cg == v && !(l & 2))
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = (i >> 1) * 64 + q8 + (l & 1) + (i & 1) * 2 + 4 * hi;
                sM[r] = v ? fmaxf(sM[r], m[i]) : m[i];
                sL[r] = v ? sL[r] + z[i] : z[i];
            }
    }
    __syncthreads();
    const int row = qb * 256 + tid;
    cseg[(size_t)seg * NP + row] = sM[tid];
    cseg[(size_t)(ns + seg) * NP + row] = sL[tid];
}

// Row reference cref ~ ln sum_j exp(s_ij) and head/tail threshold. A speed heuristic only (the gate
// decides correctness): choose the depth such that, if the scores of the row were Gaussian, the
// weight below it would be the fraction tau of the row total for which the gate bound is ~ rtarget.
__global__ void thr_kernel(const float* __restrict__ cseg, int ns, int NP, int N, int DP,
                           const double* __restrict__ st, const double* __restrict__ pst, double rtarget,
                           float* __restrict__ cref, float* __restrict__ thr, float* __restrict__ kexp,
                           float* __restrict__ frac) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= NP) return;
    float mx = -INFINITY, z = 0.0f;
    for (int i = 0; i < ns; ++i) {
        mx = fmaxf(mx, cseg[(size_t)i * NP + row]);
        z += cseg[(size_t)(ns + i) * NP + row];
    }
    const double* s = st + (size_t)row * NST;
    const double sig = s[0] * sqrt(pst[7]) + 1e-30, pr = sqrt(pst[7] * DP), lz = log((double)z);
    const float c0 = (float)(4.0 * sig + lz);
    cref[row] = c0;
    const double L = fmax(1.0, exp(lz - 0.6931471805599453 * mx));             // total / largest weight
    const double ug = pr * sqrt(1.0 / (2.0 * L - 1.0) + 0.08);                 // typical |U|
    const double hm = 1.03 * pr / pst[0];                                // typical h_j
    const double eps = coarse_eps(s, pst, DP) * hm + post_eps(s, pst, 22.0, 12.0, 30.0);
    double tau = rtarget * ug / (2.0 * (eps * pr + pool_eps(pst, 64) * hm));
    tau *= 1.0 - 0.4 / (L * L);                                          // near one-hot: |U| varies more
    const double arg = tau * exp((double)c0 - 0.5 * sig * sig) / N;
    double del = 10.0;
    if (arg < 0.5) del = c0 - sig * (sig + normcdfinv(arg));
    if (!(del >= 10.0)) del = 10.0;
    if (!(del <= 40.0)) del = 40.0;
    thr[row] = -(float)del;
    if (row < N) atomicAdd(frac, (float)normcdf((del - c0) / sig) / N);  // expected head fraction
    kexp[row] = (float)floor(15.0 + del * 1.4426950408889634 - log2(pst[6]));
}

// Two FP32 weights in [2^-14, 2^15] -> w1 + w2 in FP16 with integer instructions (the F32 -> F16
// conversion instruction is slow on V100). w1 is w cut to 11 significant bits; w - w1 >= 0 is exact
// in FP32, clamped to >= 2^-14 and rounded to 11 bits: |w - w1 - w2| <= 2^-21 w + 2^-14.
#define WMIN 6.103515625e-05f
__device__ __forceinline__ void split_w(float a, float b, unsigned& w1, unsigned& w2) {
    const unsigned ua = __float_as_uint(a) & 0xffffe000u, ub = __float_as_uint(b) & 0xffffe000u;
    const unsigned ra = __float_as_uint(fmaxf(a - __uint_as_float(ua), WMIN)) + 0x1000u;
    const unsigned rb = (__float_as_uint(fmaxf(b - __uint_as_float(ub), WMIN)) + 0x1000u) & 0xffffe000u;
    // exponent bias 127 -> 15: subtract 112 << 10 in each half; for the high half modulo 2^32
    w1 = (ua >> 13) + (ub << 3) + (0u - 0x1c000u - 0xc0000000u);
    w2 = (ra >> 13) + (rb << 3) + (0u - 0x1c000u - 0xc0000000u);
}

// ---- phase 2: coarse scores, head mask, tail weights and tail pooling. 64 queries x 64 keys.
template <int DP>
__global__ void __launch_bounds__(256) tc_tail_kernel(
    const char* __restrict__ T1, const char* __restrict__ T2, const char* __restrict__ P1,
    const char* __restrict__ P2, const float* __restrict__ tu, const float* __restrict__ pu,
    const float* __restrict__ gkey, const float* __restrict__ cref, const float* __restrict__ thr,
    const float* __restrict__ kexp, int N, int NP, int nq, int tseg, uint64_t* __restrict__ mask,
    float* __restrict__ Ut, double* __restrict__ lt, double* __restrict__ gt) {
    extern __shared__ __align__(16) char smem[];
    constexpr int K4 = DP / 4, TB = 64 * DP * 2, NB = DP / 32;
    uint2* sT1 = (uint2*)smem;
    uint2* sT2 = (uint2*)(smem + TB);
    uint2* sP1 = (uint2*)(smem + 2 * TB);
    uint2* sP2 = (uint2*)(smem + 3 * TB);
    char* sW1 = smem + 4 * TB;                               // [16][64] x 4 halves: 8 KB each
    char* sW2 = sW1 + 8192;
    float2* sU = (float2*)(sW2 + 8192);                      // [64]: unit, h^2
    unsigned short* sM = (unsigned short*)(sU + 64);         // [64][4]
    const int tid = threadIdx.x, l = tid & 31, w = tid >> 5, g = (l >> 2) & 3, hi = l >> 4;
    const int r8 = (l & 3) + 4 * hi, q8 = ((w & 1) * 4 + g) * 8, cg = w >> 1;
    const size_t bk = blockIdx.x % nq;
    const int seg = blockIdx.x / nq;
    load16(sT1, T1 + bk * TB, TB);
    load16(sT2, T2 + bk * TB, TB);
    const int q0 = q8 + (l & 1) + 4 * hi;                    // rows q0 and q0 + 2
    float un[2], cr[2], th[2], ke[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const size_t i = bk * 64 + q0 + 2 * r;
        un[r] = tu[i]; cr[r] = cref[i]; th[r] = thr[i]; ke[r] = kexp[i];
    }
    float pers[NB][8];
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i) pers[b][i] = 0.0f;
    double ls[2] = {0.0, 0.0}, gs[2] = {0.0, 0.0};
    const int KT = (N + 63) >> 6, tb = seg * tseg, te = min(KT, tb + tseg);
    Ut += (size_t)seg * NP * DP;                             // one partial U per segment
    TileRegs<TB> r1, r2;
    if (tb < te) { r1.load(P1 + (size_t)tb * TB); r2.load(P2 + (size_t)tb * TB); }
    for (int t = tb; t < te; ++t) {
        __syncthreads();
        r1.store(sP1);
        r2.store(sP2);
        if (tid < 64) sU[tid] = make_float2(pu[t * 64 + tid], gkey[t * 64 + tid]);
        __syncthreads();
        float hc[2][8], hs[2][8], lc[2][8];
#pragma unroll
        for (int i = 0; i < 16; ++i) hc[i >> 3][i & 7] = hs[i >> 3][i & 7] = lc[i >> 3][i & 7] = 0.0f;
        for (int half_d = 0; half_d < 2; ++half_d) {         // x1.y1 is exact on each half of the columns
#pragma unroll
        for (int i = 0; i < 16; ++i) { hs[i >> 3][i & 7] = hc[i >> 3][i & 7]; hc[i >> 3][i & 7] = 0.0f; }
#pragma unroll 2
        for (int k = half_d * (K4 / 2); k < (half_d + 1) * (K4 / 2); ++k) {
            const uint2 a1 = sT1[k * 64 + q8 + r8], a2 = sT2[k * 64 + q8 + r8];
            const uint2 ap = make_uint2(hadd2u(a1.x, a2.x), hadd2u(a1.y, a2.y));
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const uint2 b1 = sP1[k * 64 + cg * 16 + 8 * b + r8], b2 = sP2[k * 64 + cg * 16 + 8 * b + r8];
                mma_rc(hc[b], a1, b1);
                mma_rc(lc[b], ap, b2);
                mma_rc(lc[b], a2, b1);
            }
        }
        }
        unsigned bits[2] = {0u, 0u};
        float ts[2] = {0.0f, 0.0f}, tg[2] = {0.0f, 0.0f};
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int y = 0; y < 2; ++y) {                    // two adjacent keys -> one half2
                const int col = 8 * b + 4 * y + (l & 2);
                const float2 u0 = sU[cg * 16 + col], u1 = sU[cg * 16 + col + 1];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    float f[2];
#pragma unroll
                    for (int z = 0; z < 2; ++z) {
                        const int i = 4 * y + 2 * r + z;
                        const float u = z ? u1.x : u0.x, ka = un[r] * u;             // exact: 12 x 12 bits
                        const float v = fmaf(ka, lc[b][i], fmaf(ka, hs[b][i] + hc[b][i], -cr[r]));
                        const float e = (v <= th[r]) ? ex2f(fmaf(v, 1.44269502162933349609f, ke[r])) : 0.0f;
                        if (v > th[r]) bits[r] |= 1u << (col + z);               // NaN (no key): neither
                        ts[r] += e;
                        tg[r] = fmaf(e, z ? u1.y : u0.y, tg[r]);
                        f[z] = fmaxf(e * u, WMIN);                              // NaN -> WMIN, P = 0 there
                    }
                    unsigned w1, w2;
                    split_w(f[0], f[1], w1, w2);
                    const int off = (((cg * 16 + col) >> 2) * 64 + q0 + 2 * r) * 8 + (col & 2) * 2;
                    *(unsigned*)(sW1 + off) = w1;
                    *(unsigned*)(sW2 + off) = w2;
                }
            }
        ls[0] += ts[0];
        ls[1] += ts[1];
        gs[0] += tg[0];
        gs[1] += tg[1];
        unsigned bb = bits[0] | (bits[1] << 16);
        bb |= __shfl_xor_sync(0xffffffffu, bb, 2);
        if (!(l & 2)) {
            sM[q0 * 4 + cg] = (unsigned short)(bb & 0xffff);
            sM[(q0 + 2) * 4 + cg] = (unsigned short)(bb >> 16);
        }
        __syncthreads();
        if (tid < 64) mask[(bk * KT + t) * 64 + tid] = *(const uint64_t*)(sM + tid * 4);
        if (t + 1 < te) { r1.load(P1 + (size_t)(t + 1) * TB); r2.load(P2 + (size_t)(t + 1) * TB); }
        float mc[NB][8], cc[NB][8];
#pragma unroll
        for (int b = 0; b < NB; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) mc[b][i] = cc[b][i] = 0.0f;
#pragma unroll 2
        for (int k = 0; k < 16; ++k) {
            const uint2 a1 = *(const uint2*)(sW1 + (k * 64 + q8 + r8) * 8);
            const uint2 a2 = *(const uint2*)(sW2 + (k * 64 + q8 + r8) * 8);
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const int ix = ((cg * (DP / 4) + 8 * b) / 4 + hi) * 64 + k * 4 + (l & 3);
                const uint2 b1 = sP1[ix], b2 = sP2[ix];
                mma_rr(mc[b], a1, b1);
                mma_rr(cc[b], a1, b2);
                mma_rr(cc[b], a2, b1);
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) pers[b][i] += mc[b][i] + cc[b][i];
    }
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i)
            Ut[(bk * 64 + q0 + (i & 2)) * DP + cg * (DP / 4) + 8 * b + (i & 4) + (l & 2) + (i & 1)] = pers[b][i];
    atomicAdd(lt + bk * 64 + q0, ls[0]);
    atomicAdd(lt + bk * 64 + q0 + 2, ls[1]);
    atomicAdd(gt + bk * 64 + q0, gs[0]);
    atomicAdd(gt + bk * 64 + q0 + 2, gs[1]);
}

// ---- phase 3: head in FP64 + bound. LANES threads per query; lane n owns columns 2 LANES i + 2 n + {0, 1}.
// exp(x) for |x| < 700, relative error < 2e-10: x = k ln2 + r, |r| <= 0.3466,
//   e^r = 1 + r + r^2 (1/2 + r/6 + r^2 q(r)),  q(r) = 1/4! + r/5! + ... + r^5/9!.
// q is evaluated in FP32; it enters multiplied by r^4 <= 0.0145, so its rounding matters little.
// Largest error on a grid of 2e6 points in r: 5.8e-11.
__device__ __forceinline__ double exp_small(double x) {
    const double MAGIC = 6755399441055744.0;
    const double kt = fma(x, 1.4426950408889634, MAGIC);
    const int k = __double2loint(kt);
    const double r = fma(kt - MAGIC, -6.93147180559945309e-01, x), r2 = r * r;
    const float f = (float)r;
    float q = fmaf(f, 2.75573192e-06f, 2.48015873e-05f);
    q = fmaf(q, f, 1.98412698e-04f);
    q = fmaf(q, f, 1.38888889e-03f);
    q = fmaf(q, f, 8.33333333e-03f);
    q = fmaf(q, f, 4.16666667e-02f);
    const double h = fma(r2, (double)q, fma(r, 1.66666666666666657e-01, 0.5));
    const double p = fma(r2, h, 1.0 + r);
    return __hiloint2double(__double2hiint(p) + (k << 20), __double2loint(p));
}
template <int LANES>
__device__ __forceinline__ double sum_lanes(double v) {
#pragma unroll
    for (int o = LANES / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Bound on |computed energy - exact energy| / exact energy of one row (derivation: top of the file).
//   lt, lh: tail and head weight sums; gt = sum_tail w_j h_j^2; un = |U|; uut = U . (sum_tail w_j P_j).
__device__ __forceinline__ double gate_bound(const double* s, const double* pst, int DP, int N, double del,
                                             double k, double lt, double gt, double lh, double un, double uut,
                                             int tseg) {
    const double eps = coarse_eps(s, pst, DP), V = del + 10.0;
    if (!(eps <= 0.01)) return INFINITY;
    const double U = 1.1920929e-7, Pm = pst[0], post = post_eps(s, pst, V, del, k);
    if (!(eps + post <= 0.01)) return INFINITY;             // e^x - 1 <= 1.01 x needs both small
    gt *= 1.0 + 1e-5;
    // sum_tail w_j |P_j - U|^2, with |P_j| <= Pm h_j
    const double var = fmax(0.0, Pm * Pm * gt - 2.0 * uut + un * un * lt) + 1e-4 * Pm * Pm * lt;
    const double score = 1.01 * (eps * sqrt(gt) + post * sqrt(lt)) * sqrt(var);
    const double pool = pool_eps(pst, tseg) * sqrt(lt * gt) + 8.0 * U * lt * un;
    // weights cut off by the FP16 range, and the rounding of keys deeper than V
    const double cut = N * (1.220703125e-4 * 5800.0 * exp2(-k) + exp(-V) * 4.0 * post * Pm);
    // head: exp_small, and FP64 rounding of the scores (<= (DP + 8) 2^-52 |T_i| |P_j| / sqrt(D))
    const double head = 2.0 * Pm * lh * (2e-10 + (DP + 8) * 2.4e-16 * s[0] * Pm);
    const double d = 1.02 * (score + pool + cut + head) / (lt + lh);
    if (!(d < 0.01 * un)) return INFINITY;
    return d * (2.0 * un + d) / ((un - d) * (un - d));
}

// Rows sorted into blocks by head size: perm orders the rows by popcount bucket.
__global__ void count_kernel(const uint64_t* __restrict__ mask, int N, int KT, int* __restrict__ nh) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
    if (row >= N) return;
    const uint64_t* mp = mask + (size_t)(row >> 6) * KT * 64 + (row & 63);
    int c = 0;
    for (int t = l; t < KT; t += 32) c += __popcll(mp[(size_t)t * 64]);
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (l == 0) nh[row] = c;
}

// hist[b]: rows with 255 - b = floor(16 log2(count + 1)); then exclusive prefix sum; then scatter.
__device__ __forceinline__ int bucket(int c) { return 255 - min(255, (int)(16.0f * log2f((float)(c + 1)))); }
__global__ void hist_kernel(const int* __restrict__ nh, int N, int* __restrict__ hist) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) atomicAdd(hist + bucket(nh[i]), 1);
}
__global__ void prefix_kernel(int* __restrict__ hist) {
    __shared__ int h[256];
    h[threadIdx.x] = hist[threadIdx.x];
    __syncthreads();
    int c = 0;
    for (int i = 0; i < (int)threadIdx.x; ++i) c += h[i];
    hist[threadIdx.x] = c;
}
__global__ void perm_kernel(const int* __restrict__ nh, int N, int* __restrict__ hist, int* __restrict__ perm) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) perm[atomicAdd(hist + bucket(nh[i]), 1)] = i;
}

// Block = 512 / LANES queries x one key segment. KBT key tiles at a time are read through L1; a barrier in
// between keeps the queries of a block on the same keys.
#define KBT 8
template <int LANES, int SL>
__global__ void __launch_bounds__(512) tc_head_kernel(
    const double* __restrict__ T, const double* __restrict__ P, const uint64_t* __restrict__ mask,
    const int* __restrict__ perm, const float* __restrict__ cref, int N, int NP, int nq, int tseg,
    double rinv, double* __restrict__ Uh, double* __restrict__ lhs) {
    constexpr int DP = LANES * SL;
    const int tid = threadIdx.x, ln = tid % LANES;
    const int qi = (blockIdx.x % nq) * (512 / LANES) + tid / LANES, seg = blockIdx.x / nq;
    const bool act = qi < N;
    const int row = act ? perm[qi] : 0;
    const int KT = (N + 63) >> 6, tb = seg * tseg, te = min(KT, tb + tseg);
    double q[SL], u[SL];
#pragma unroll
    for (int i = 0; i < SL; i += 2) {
        const double2 v = *(const double2*)(T + (size_t)row * DP + i * LANES + 2 * ln);
        q[i] = v.x; q[i + 1] = v.y; u[i] = u[i + 1] = 0.0;
    }
    const double c = (double)cref[row];
    const uint64_t* mp = mask + ((size_t)(row >> 6) * KT) * 64 + (row & 63);
    double lh = 0.0;
    for (int t0 = tb; t0 < te; t0 += KBT) {
        const int t1 = min(te, t0 + KBT);
        __syncthreads();
        const double2* kp = (const double2*)(P + (size_t)t0 * 64 * DP) + ln;
        int t = t0;
        uint64_t m = act ? mp[(size_t)t * 64] : 0, mn = (act && t + 1 < t1) ? mp[(size_t)(t + 1) * 64] : 0;
        while (true) {
            while (m == 0 && t < t1 - 1) {                     // mn: next word, loaded one step ahead
                ++t;
                m = mn;
                mn = (act && t + 1 < t1) ? mp[(size_t)(t + 1) * 64] : 0;
            }
            const bool go = m != 0;
            if (!__any_sync(0xffffffffu, go)) break;           // whole warp together for the shuffles
            const int j = go ? (t - t0) * 64 + __ffsll((long long)m) - 1 : 0;
            m &= m - 1;
            double p[SL], s[4];
#pragma unroll
            for (int i = 0; i < SL; i += 2) {
                                const double2 v = kp[j * (DP / 2) + (i >> 1) * LANES];
                p[i] = v.x; p[i + 1] = v.y;
            }
#pragma unroll
            for (int i = 0; i < SL; ++i) s[i & 3] = i < 4 ? q[i] * p[i] : fma(q[i], p[i], s[i & 3]);
            const double dot = sum_lanes<LANES>((s[0] + s[1]) + (s[2] + s[3]));
            const double wgt = go ? exp_small(fma(dot, rinv, -c)) : 0.0;
            lh += wgt;
#pragma unroll
            for (int i = 0; i < SL; ++i) u[i] = fma(wgt, p[i], u[i]);
        }
    }
    if (!act) return;
    double* o = Uh + ((size_t)seg * NP + row) * DP + 2 * ln;
#pragma unroll
    for (int i = 0; i < SL; i += 2) *(double2*)(o + i * LANES) = make_double2(u[i], u[i + 1]);
    if (ln == 0) lhs[(size_t)seg * NP + row] = lh;
}

// ---- phase 4: energy_i = |U_h + U_t|^2 / (l_h + l_t)^2 and its error bound. One warp per row.
__global__ void final_kernel(const double* __restrict__ Uh, const double* __restrict__ lhs, int nsh,
                             const float* __restrict__ Ut, const double* __restrict__ lt,
                             const double* __restrict__ gt, int nst, int tseg, double rmax,
                             const float* __restrict__ thr, const float* __restrict__ kexp,
                             const double* __restrict__ st, const double* __restrict__ pst, int N, int NP, int DP,
                             double* __restrict__ energy, double* __restrict__ rb, int* __restrict__ nbad) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31;
    if (row >= N) return;
    const double k = kexp[row], ik = exp2(-k), l_t = lt[row] * ik;
    double l_h = 0.0, e = 0.0, ut = 0.0;
    for (int i = 0; i < nsh; ++i) l_h += lhs[(size_t)i * NP + row];
    for (int d = l; d < DP; d += 32) {
        double h = 0.0, t = 0.0;
        for (int i = 0; i < nsh; ++i) h += Uh[((size_t)i * NP + row) * DP + d];
        for (int i = 0; i < nst; ++i) t += Ut[((size_t)i * NP + row) * DP + d];
        const double v = fma(t, ik, h);
        e = fma(v, v, e);
        ut = fma(v, t * ik, ut);
    }
    const double L = l_h + l_t;
    e = sum32(e) / (L * L);
    ut = sum32(ut) / L;
    if (l == 0) {
        energy[row] = e;
        const double r = gate_bound(st + (size_t)row * NST, pst, DP, N, -(double)thr[row], k, l_t, gt[row] * ik,
                                    l_h, sqrt(e), ut, tseg);
        rb[row] = r;
        if (!(r <= rmax)) atomicAdd(nbad, 1);
    }
}

template <class F>
static F big_smem(F f) {
    cudaFuncSetAttribute((const void*)f, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    return f;
}
#define F32 const float*
#define F64 const double*
// Number of key segments: nq query blocks x ns segments of ceil(KT / ns) tiles on nsm SMs.
static int nsm() {
    static int n = 0;
    if (!n) { cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); n = p.multiProcessorCount; }
    return n;
}
EXPORT int lf_tc_segments(int nq, int KT, int maxs) {
    int best = 1;
    long bc = -1;
    for (int s = 1; s <= maxs && s <= KT; ++s) {
        const long c = (long)((nq * s + nsm() - 1) / nsm()) * ((KT + s - 1) / s) * 64 + s;
        if (bc < 0 || c < bc) { bc = c; best = s; }
    }
    return best;
}
template <int DP>
static void max_launch(const void* T1, const void* P1, F32 tu, F32 pu, F64 st, F64 pst, int N, int NP, int ns,
                       float* cseg,                       cudaStream_t s) {
    static auto f = big_smem(tc_max_kernel<DP>);
    const int nq = NP / 256, KT = (N + 63) / 64;
    f<<<nq * ns, 256, 5 * 64 * DP * 2 + 256 + 2048, s>>>((const char*)T1, (const char*)P1, tu, pu, st, pst, N, NP, nq,
                                                         ns, (KT + ns - 1) / ns, cseg);
}
EXPORT void lf_tc_max(const void* T1, const void* P1, F32 tu, F32 pu, F64 st, F64 pst, int N, int NP, int DP,
                      int ns, double rt, float* cseg, float* cref, float* thr, float* ke, float* frac,
                      cudaStream_t s) {
    if (DP == 64) max_launch<64>(T1, P1, tu, pu, st, pst, N, NP, ns, cseg, s);
    else if (DP == 96) max_launch<96>(T1, P1, tu, pu, st, pst, N, NP, ns, cseg, s);
    else max_launch<128>(T1, P1, tu, pu, st, pst, N, NP, ns, cseg, s);
    cudaMemsetAsync(frac, 0, sizeof(float), s);
    thr_kernel<<<NP / 256, 256, 0, s>>>(cseg, ns, NP, N, DP, st, pst, rt, cref, thr, ke, frac);
}
template <int DP>
static void tail_launch(const void* T1, const void* T2, const void* P1, const void* P2, F32 tu, F32 pu, F32 gk,
                        F32 cref, F32 thr, F32 ke, int N, int NP, int ns, uint64_t* mask, float* Ut, double* lt, double* gt,
                        cudaStream_t s) {
    static auto f = big_smem(tc_tail_kernel<DP>);
    const int nq = (N + 63) / 64;
    f<<<nq * ns, 256, 4 * 64 * DP * 2 + 16384 + 512 + 512, s>>>(
        (const char*)T1, (const char*)T2, (const char*)P1, (const char*)P2, tu, pu, gk, cref, thr, ke, N, NP, nq,
        (nq + ns - 1) / ns, mask, Ut, lt, gt);
}
template <int LANES, int SL>
static void head_launch(F64 T, F64 P, const void* mask, const int* perm, F32 cref, int N, int NP, int ns,
                        double rinv, double* Uh, double* lh, cudaStream_t s) {
    const int nb = 512 / LANES, nq = (N + nb - 1) / nb, KT = (N + 63) / 64;
    tc_head_kernel<LANES, SL><<<nq * ns, 512, 0, s>>>(T, P, (const uint64_t*)mask, perm, cref, N, NP, nq,
                                                      (KT + ns - 1) / ns, rinv, Uh, lh);
}
// Tail and head sums.
EXPORT void lf_tc_run(F64 T, F64 P, const void* T1, const void* T2, const void* P1, const void* P2, F32 tu, F32 pu,
                      F32 gk, F32 cref, F32 thr, F32 ke, int N, int NP, int DP, double rinv, int nst, int nsh,
                      void* mask, float* Ut, double* lt, double* gt, double* Uh, double* lh, int* nh, int* perm,
                      int* hist, cudaStream_t s) {
    uint64_t* m = (uint64_t*)mask;
    cudaMemsetAsync(lt, 0, NP * sizeof(double), s);
    cudaMemsetAsync(gt, 0, NP * sizeof(double), s);
    cudaMemsetAsync(hist, 0, 256 * sizeof(int), s);
#define TAIL(d) tail_launch<d>(T1, T2, P1, P2, tu, pu, gk, cref, thr, ke, N, NP, nst, m, Ut, lt, gt, s)
    if (DP == 64) TAIL(64);
    else if (DP == 96) TAIL(96);
    else TAIL(128);
    count_kernel<<<(N + 7) / 8, 256, 0, s>>>(m, N, (N + 63) / 64, nh);
    hist_kernel<<<(N + 255) / 256, 256, 0, s>>>(nh, N, hist);
    prefix_kernel<<<1, 256, 0, s>>>(hist);
    perm_kernel<<<(N + 255) / 256, 256, 0, s>>>(nh, N, hist, perm);
#define HEAD(a, b) head_launch<a, b>(T, P, mask, perm, cref, N, NP, nsh, rinv, Uh, lh, s)
    if (DP == 64) HEAD(4, 16);
    else if (DP == 96) HEAD(8, 12);
    else HEAD(8, 16);
}
// Energy, bound, and nbad (one int) = number of rows whose bound is not <= rmax.
EXPORT void lf_tc_final(F64 Uh, F64 lh, int nsh, F32 Ut, F64 lt, F64 gt, int nst, double rmax, F32 thr, F32 ke,
                        F64 stT, F64 pst, int N, int NP, int DP, double* energy, double* rb, int* nbad,
                        cudaStream_t s) {
    cudaMemsetAsync(nbad, 0, sizeof(int), s);
    final_kernel<<<(N + 7) / 8, 256, 0, s>>>(Uh, lh, nsh, Ut, lt, gt, nst, ((N + 63) / 64 + nst - 1) / nst, rmax, thr,
                                             ke, stT, pst, N, NP, DP, energy, rb, nbad);
}
