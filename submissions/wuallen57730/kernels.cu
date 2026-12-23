// LegacyFlow CUDA kernels (FP64 grid, V100 sm_70).
// Built into libkernels.so by build.sh and loaded from solution.py with ctypes.
// Every entry point takes a cudaStream_t (a torch stream) and only enqueues work.
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#define EXPORT extern "C" __attribute__((visibility("default")))

// Launch errors are recorded per host thread; solution.py calls this once per solve().
// g_plan_err is set when no valid tiling exists for a launch (see tb_plan).
static int g_plan_err = 0;
EXPORT int lf_last_error() {
    const int e = (int)cudaGetLastError(), q = g_plan_err;
    g_plan_err = 0;
    return e ? e : q;
}

// ===========================================================================
// 1. Stencil. Same expression order as legacy_sim.py:
//   lap = up + down + left + right - 4c ; rhs = 0.2 lap - 0.1 tanh(c) + 0.05 sin(c)
//   next = c + dt * rhs
// The roundings are spelled out (__dadd_rn / __fma_rn) so that every kernel below produces the
// same bits no matter how the compiler would otherwise contract mul + add into fma:
//   lap = fma(c, -4, ((up + dn) + lf) + rt), rhs = fma(sin c, 0.05, fma(lap, 0.2, -0.1 tanh c)),
//   next = fma(rhs, dt, c).
// ===========================================================================
__device__ __forceinline__ double lap5(double c, double up, double dn, double lf, double rt) {
    return __fma_rn(c, -4.0, __dadd_rn(__dadd_rn(__dadd_rn(up, dn), lf), rt));
}
__device__ __forceinline__ double cell_update(double c, double up, double dn, double lf,
                                              double rt, double dt) {
    double lap = lap5(c, up, dn, lf, rt);
    double rhs = __fma_rn(sin(c), 0.05, __fma_rn(lap, 0.2, __dmul_rn(tanh(c), -0.1)));
    return __fma_rn(rhs, dt, c);
}

// Reaction term R(c) = -0.1 tanh(c) + 0.05 sin(c) with the transcendental parts in FP32 (tsc32).
// cf = fl32(c), r = c - cf (exact in FP64), and R(c) = R(cf) + R'(cf) r + E2, with
// R'(x) = -0.1 (1 - tanh^2 x) + 0.05 cos x and |E2| <= r^2 / 2 * max|R''| <= 0.127 r^2 / 2.
// Error of react_mix(c) against the exact R(c), for |c| <= MIX_CMAX = 64:
//   main term: R(cf) formed in FP64 from the FP32 tanh and sin, checked against FP64 libm on
//     every float in [-64, 64]: max 1.79e-8 (|tanh err| <= 1.79e-7, |sin err| <= 8.8e-8);
//   correction: |r| <= 2^-19 (half an FP32 ulp below 64); R'(cf) in FP32 is within 1.9e-8
//     (same exhaustive check) and E2 <= 1.2e-13, so this term adds < 1e-13;
//   => delta_R <= 1.8e-8 per evaluation; the bound below uses 2.0e-8.
// Propagation (the solver gates on this, see lf_mix_ok): an error e in the grid evolves as
//   e' = (1 - 0.8 dt) e + 0.2 dt (e_up + e_dn + e_lf + e_rt) + dt (R(c + e) - R(c)) + dt delta_R,
// and R(c + e) - R(c) = R'(xi) e with R' in [-0.15, 0.05] (tanh' in (0, 1], |cos| <= 1). For
// 0 <= dt <= 1 the centre weight 1 - 0.8 dt + dt R' is >= 1 - 0.95 dt > 0, so in the max norm
// |e'| <= (1 + 0.05 dt) |e| + dt delta_R, and after n steps
//   |e_n| <= delta_R ((1 + 0.05 dt)^n - 1) / 0.05        (FP64 rounding adds ~1e-15 relative)
//   steps 30,  dt 0.25 (hack bounds):  9.03 * 2.0e-8 = 1.8e-7
//   steps 160, dt 0.05:                9.83 * 2.0e-8 = 2.0e-7
// The tolerance is 1e-6 + 1e-5 |ref| >= 1e-6. lf_mix_ok accepts a run only if this bound is
// <= 5e-7; cells with |c| > MIX_CMAX (or NaN) take the FP64 path, which adds no error.
#define MIX_CMAX 64.0
__device__ __forceinline__ float rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
// tanh, sin, cos of x in FP32 without branches (so that the K cells of an iteration interleave).
// tanh x = sign(x) (1 - 2 / (1 + e^{2|x|})); sin / cos: x = k pi/2 + r with the 3-part
// Cody-Waite constants and minimax polynomials of the CUDA sincosf implementation.
__device__ __forceinline__ void tsc32(float x, float& th, float& sn, float& cs) {
    const float e = ex2_approx(fabsf(x) * 2.88539008f);            // e^{2|x|}, inf above 44
    th = copysignf(fmaf(-2.0f, rcp_approx(1.0f + e), 1.0f), x);
    const float kr = fmaf(x, 0.636619772f, 12582912.0f);           // + 1.5 * 2^23: rint
    const int q = __float_as_int(kr);                              // low bits = k mod 4
    const float k = kr - 12582912.0f;
    float r = fmaf(k, -1.57079625129699707031f, x);
    r = fmaf(k, -7.54978941586159635335e-08f, r);
    r = fmaf(k, -5.39030252995776476554e-15f, r);
    const float r2 = r * r;
    float ps = fmaf(r2, -__int_as_float(0x394d4153), 8.33270326e-3f);
    ps = fmaf(r2, ps, -1.66666627e-1f);
    ps = fmaf(r2 * r, ps, r);
    float pc = fmaf(r2, __int_as_float(0x37cbac00), -1.38878601e-3f);
    pc = fmaf(r2, pc, 4.16667275e-2f);
    pc = fmaf(r2, pc, -4.99999970e-1f);
    pc = fmaf(r2, pc, 1.0f);
    sn = (q & 1) ? pc : ps;
    cs = (q & 1) ? ps : pc;
    if (q & 2) sn = -sn;
    if ((q + 1) & 2) cs = -cs;
}
__device__ __forceinline__ double react_mix(double c) {
    const float cf = __double2float_rn(c);
    const float rf = __double2float_rn(c - (double)cf);
    float th, s, co;
    tsc32(cf, th, s, co);
    const float dr = fmaf(0.05f, co, -0.1f * fmaf(-th, th, 1.0f));     // R'(cf)
    return __fma_rn(-0.1, (double)th, __fma_rn(0.05, (double)s, (double)(dr * rf)));
}
// FP32 reaction without the range check (the caller checks |c| <= MIX_CMAX).
__device__ __forceinline__ double cell_fast(double c, double up, double dn, double lf, double rt,
                                            double dt) {
    return __fma_rn(__fma_rn(lap5(c, up, dn, lf, rt), 0.2, react_mix(c)), dt, c);
}
__device__ __forceinline__ double cell_mix(double c, double up, double dn, double lf, double rt,
                                           double dt) {
    if (fabs(c) <= MIX_CMAX) return cell_fast(c, up, dn, lf, rt, dt);
    return cell_update(c, up, dn, lf, rt, dt);
}

template <bool MIX>
__device__ __forceinline__ double cell(double c, double up, double dn, double lf, double rt,
                                       double dt) {
    if (MIX) return cell_mix(c, up, dn, lf, rt, dt);
    return cell_update(c, up, dn, lf, rt, dt);
}

// ---------------------------------------------------------------------------
// 1a. K steps per launch (temporal blocking).
// A launch advances a region from step s0 (level 0) to s0 + K (level K). Rows are indexed by an
// iteration number i: level t holds row  off + i - 2t  (mod H). Level t at iteration i needs
// level t-1 at iterations i-3, i-2, i-1 (rows r-1, r, r+1), all from earlier iterations, so the
// K cells a thread computes per iteration are independent of each other.
// A block owns Wo output columns and hy output iterations and sweeps i upward. Per iteration it
// loads level 0 and computes levels 1..K; each thread keeps iterations i-3..i-1 of every level of
// its column in registers, and left/right neighbours go through shared memory (3 buffers by
// i mod 3, one __syncthreads per iteration). Level t is computed on columns widened by K - t and
// on iterations [a - 3(K-t), b - (K-t)): the halo that overlapping blocks recompute. Every value
// is the same function of the same inputs as in a one-step-per-launch loop, so results are
// bitwise identical to it.
// Valid region: level t exists only on iterations [ib0 + DB t, ie0 + DE t). The two rows just
// outside it that a level may need come from frontier buffers: ft = the two top rows of the band
// below, fh = the two bottom rows of band 0 (see 1b). Layout: f[(step * 2 + j) * W + x].
// ---------------------------------------------------------------------------
#define TB_KMAX 4
#define TB_MAXT 512

struct TbTile {
    const double* src;
    double* dst;
    const double* ft_in;     // rows below the valid region, per step (or null)
    double* ft_out;          // this region's two top rows, per step (or null)
    const double* fh_in;     // rows above the valid region, per step (or null)
    double* fh_out;          // this region's two bottom rows, per step (or null)
    int H, W, s0, off, ib0, ie0, oa, ob, hy, wo;
    double dt;
};

__device__ __forceinline__ int wrap(int v, int n) {
    v %= n;
    return v < 0 ? v + n : v;
}

// Region kinds (see 1b): 0 = whole periodic grid, 1 = T0, 2 = P_b, 3 = R0. DB / DE: growth of
// the valid iteration range per level, [ib0 + DB t, ie0 + DE t).
template <int KIND> struct TbKind;
template <> struct TbKind<0> { static constexpr int DB = 0, DE = 0; };
template <> struct TbKind<1> { static constexpr int DB = 3, DE = 1; };
template <> struct TbKind<2> { static constexpr int DB = 1, DE = 1; };
template <> struct TbKind<3> { static constexpr int DB = 1, DE = 3; };

template <int K, int KIND, bool MIX>
__global__ void __launch_bounds__(TB_MAXT) tb_kernel(const TbTile p) {
    constexpr int DB = TbKind<KIND>::DB, DE = TbKind<KIND>::DE;
    constexpr bool LIM = KIND != 0;                       // valid range limited
    constexpr bool EXT_LO = DB == 1, EXT_HI = DE == 3;    // frontier rows read below / above
    constexpr bool FT_OUT = KIND == 1 || KIND == 2, FH_OUT = KIND == 1;
    extern __shared__ double sh[];               // [3][K][BT + 2]
    const int BT = blockDim.x, LD = BT + 2, lx = threadIdx.x;
    for (int j = lx; j < 3 * K * LD; j += BT) sh[j] = 0.0;
    const int W = p.W, H = p.H;
    const int x0 = blockIdx.x * p.wo;
    const int gx = wrap(x0 - K + lx, W);         // column of this thread (halo included)
    const int ox = x0 + lx - K;                  // output column
    const bool outc = lx >= K && lx < K + p.wo && ox < W;
    const int a = p.oa + blockIdx.y * p.hy;
    const int nb = min(p.hy, p.ob - a);          // output iterations of this block
    const bool first = blockIdx.y == 0, last = a + nb == p.ob;
    // Level t is computed at iteration i iff u = i - a in [-3(K-t), nb - (K-t)) and (LIM)
    // vb = i - ib0 >= DB t, ve = i - ie0 < DE t. It is needed (by level t+1) on the same u range
    // and on vb >= DB t - 2 (EXT_LO) / ve < DE t + 2 (EXT_HI): those two extra rows are frontier rows.
    auto on = [&](int t, int u, int vb, int ve) -> bool {
        return u >= -3 * (K - t) && u < nb - (K - t) && (!LIM || (vb >= DB * t && ve < DE * t));
    };
    auto ext = [&](int t, int u, int vb, int ve) -> double {     // frontier row, or 0 if unused
        if (u >= -3 * (K - t) && u < nb - (K - t)) {
            const size_t s = (size_t)(p.s0 + t) * 2;
            if (EXT_LO && vb >= DB * t - 2 && vb < DB * t) return p.ft_in[(s + (vb - DB * t + 2)) * W + gx];
            if (EXT_HI && ve >= DE * t && ve < DE * t + 2) return p.fh_in[(s + (ve - DE * t)) * W + gx];
        }
        return 0.0;
    };
    auto level0 = [&](int i, int row) -> double {
        const int u = i - a, vb = i - p.ib0, ve = i - p.ie0;
        if (on(0, u, vb, ve)) return __ldg(p.src + (size_t)row * W + gx);
        return (EXT_LO || EXT_HI) ? ext(0, u, vb, ve) : 0.0;
    };
    double v0[K], v1[K], v2[K];                  // level t at iterations i-3, i-2, i-1
#pragma unroll
    for (int t = 0; t < K; ++t) v0[t] = v1[t] = v2[t] = 0.0;
    int i = a - 3 * K;
    if (LIM) i = max(i, p.ib0 + DB - 3);         // first iteration where level 0 is needed
    int r2 = wrap(p.off + i + 2, H);             // level-0 row of iteration i + 2
    int rk = wrap(p.off + i - 2 * K, H);         // level-K row of iteration i
    int bw = 0;                                  // shared buffer of iteration i (i mod 3)
    __syncthreads();
    double n1 = level0(i, wrap(p.off + i, H));   // level 0 at iterations i, i + 1 (prefetched)
    double n2 = level0(i + 1, wrap(p.off + i + 1, H));
    const int iend = a + nb;
#pragma unroll 1
    for (; i < iend; ++i) {
        const int br = bw == 2 ? 0 : bw + 1;     // buffer of iteration i-2 ((i+1) mod 3)
        const double* sr = sh + br * K * LD;
        double* sw = sh + bw * K * LD;
        const int u = i - a, vb = i - p.ib0, ve = i - p.ie0;
        double nw[K + 1];
        nw[0] = n1;
        n1 = n2;
        n2 = level0(i + 2, r2);
        r2 = r2 + 1 == H ? 0 : r2 + 1;
        // every level computed (all but the first / last few iterations): straight-line code
        const bool all_on = u >= 0 && u <= nb - K && (!LIM || (vb >= DB * K && ve < DE));
        if (all_on) {
            bool slow = false;
#pragma unroll
            for (int t = 1; t <= K; ++t) {
                const double c = v1[t - 1];
                if (MIX) {
                    nw[t] = cell_fast(c, v0[t - 1], v2[t - 1], sr[(t - 1) * LD + lx],
                                      sr[(t - 1) * LD + lx + 2], p.dt);
                    slow |= !(fabs(c) <= MIX_CMAX);
                    continue;
                }
                nw[t] = cell_update(c, v0[t - 1], v2[t - 1], sr[(t - 1) * LD + lx],
                                    sr[(t - 1) * LD + lx + 2], p.dt);
            }
            if (MIX && __any_sync(0xffffffffu, slow)) {     // |c| > MIX_CMAX or NaN: FP64
#pragma unroll
                for (int t = 1; t <= K; ++t)
                    if (!(fabs(v1[t - 1]) <= MIX_CMAX))
                        nw[t] = cell_update(v1[t - 1], v0[t - 1], v2[t - 1], sr[(t - 1) * LD + lx],
                                            sr[(t - 1) * LD + lx + 2], p.dt);
            }
        } else {
#pragma unroll
            for (int t = 1; t <= K; ++t) {
                if (on(t, u, vb, ve)) {
                    nw[t] = cell<MIX>(v1[t - 1], v0[t - 1], v2[t - 1], sr[(t - 1) * LD + lx],
                                      sr[(t - 1) * LD + lx + 2], p.dt);
                } else {
                    nw[t] = (t < K && (EXT_LO || EXT_HI)) ? ext(t, u, vb, ve) : 0.0;
                }
            }
        }
        if (outc && on(K, u, vb, ve)) p.dst[(size_t)rk * W + ox] = nw[K];
        rk = rk + 1 == H ? 0 : rk + 1;
        // frontier rows of this region: level t owns u in [t - K, nb + t - K) (first / last
        // block: unbounded below / above)
        if ((FT_OUT || FH_OUT) && outc && ((FT_OUT && ve >= -2) || (FH_OUT && vb < DB * K + 2))) {
#pragma unroll
            for (int t = 0; t <= K; ++t) {
                if (t == 0 && p.s0 != 0) continue;   // written by the previous launch
                if ((!first && u < t - K) || (!last && u >= nb + t - K)) continue;
                const size_t s = (size_t)(p.s0 + t) * 2;
                if (FT_OUT && ve >= DE * t - 2 && ve < DE * t) p.ft_out[(s + (ve - DE * t + 2)) * W + ox] = nw[t];
                if (FH_OUT && vb >= DB * t && vb < DB * t + 2) p.fh_out[(s + (vb - DB * t)) * W + ox] = nw[t];
            }
        }
#pragma unroll
        for (int t = 0; t < K; ++t) {
            sw[t * LD + lx + 1] = nw[t];
            v0[t] = v1[t];
            v1[t] = v2[t];
            v2[t] = nw[t];
        }
        bw = br;
        __syncthreads();
    }
}

typedef void (*TbFn)(const TbTile);
template <int KIND, bool MIX>
static TbFn tb_fn(int K) {
    switch (K) {
        case 1: return tb_kernel<1, KIND, MIX>;
        case 2: return tb_kernel<2, KIND, MIX>;
        case 3: return tb_kernel<3, KIND, MIX>;
        default: return tb_kernel<4, KIND, MIX>;
    }
}
template <bool MIX>
static TbFn tb_fn2(int K, int kind) {
    switch (kind) {
        case 0: return tb_fn<0, MIX>(K);
        case 1: return tb_fn<1, MIX>(K);
        case 2: return tb_fn<2, MIX>(K);
        default: return tb_fn<3, MIX>(K);
    }
}
static TbFn tb_get(int K, int kind, int mix) {
    if (mix) return tb_fn2<true>(K, kind);
    return tb_fn2<false>(K, kind);
}
static size_t tb_smem(int K, int BT) { return sizeof(double) * 3 * K * (BT + 2); }

// Resident blocks per SM for one kernel instance and block size; cached.
static int g_sms = 0;
static int g_occ[TB_KMAX + 1][4][2][TB_MAXT / 32 + 1];
static bool g_attr[TB_KMAX + 1][4][2];
static TbFn tb_fn_ready(int K, int kind, int mix) {    // allows > 48 KB dynamic shared memory
    TbFn f = tb_get(K, kind, mix);
    if (!g_attr[K][kind][mix]) {
        cudaFuncSetAttribute((const void*)f, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        g_attr[K][kind][mix] = true;
    }
    return f;
}
static int tb_occ(int K, int kind, int mix, int BT) {
    int& o = g_occ[K][kind][mix][BT / 32];
    if (o == 0) {
        int n = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, (const void*)tb_fn_ready(K, kind, mix), BT,
                                                          tb_smem(K, BT)) != cudaSuccess || n <= 0)
            n = -1;
        o = n;
    }
    return o;
}

// Picks the strip count (-> threads per block) and the tile height for one launch with `rows`
// output iterations. Cost = waves x (threads resident per SM, but at least TB_SAT: fewer cannot
// hide the latencies, measured on V100) x per-block iterations, where a block sweeps hy + 3K
// iterations and its levels add up to K hy + 1.5 K (K - 1) cell rows, plus a fixed per-iteration
// cost (level-0 load, shared-memory exchange, barrier) relative to one cell.
#define TB_SAT 640
static void tb_plan(int W, int rows, int K, int kind, int mix, int* ns_o, int* bt_o, int* hy_o) {
    if (g_sms == 0) {
        int d = 0;
        cudaGetDevice(&d);
        cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, d);
        if (g_sms <= 0) g_sms = 1;
    }
    static const int HY[] = {4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256};
    const double fixed = mix ? 0.4 : 0.2;
    double best = 1e300;
    int bns = 1, bbt = 32, bhy = HY[0];
    // A strip plus its halo must fit in TB_MAXT threads, so wide grids need at least ns0 strips.
    const int ns0 = (W + 2 * K <= TB_MAXT) ? 1 : (W + TB_MAXT - 2 * K - 1) / (TB_MAXT - 2 * K);
    for (int ns = ns0; ns < ns0 + 32; ++ns) {
        const int wo = (W + ns - 1) / ns;
        if (ns > 1 && wo < 2 * K) break;
        const int bt = 32 * ((wo + 2 * K + 31) / 32);
        if (bt > TB_MAXT) continue;
        const int occ = tb_occ(K, kind, mix, bt);
        if (occ <= 0) continue;
        for (int hy : HY) {
            const int nt = (rows + hy - 1) / hy;
            const long per_sm = ((long)ns * nt + g_sms - 1) / g_sms;
            const long waves = (per_sm + occ - 1) / occ;
            const long conc = per_sm < occ ? per_sm : occ;
            const double lanes = (double)(conc * bt > TB_SAT ? conc * bt : TB_SAT);
            const double work = K * (double)hy + 1.5 * K * (K - 1.0) + fixed * (hy + 3.0 * K);
            const double cost = waves * lanes * work;
            if (cost < best) { best = cost; bns = ns; bbt = bt; bhy = hy; }
            if (nt == 1) break;
        }
    }
    if (best == 1e300) g_plan_err = (int)cudaErrorInvalidConfiguration;   // solve() raises
    *ns_o = bns; *bt_o = bbt; *hy_o = bhy;
}

// Launch plans are cached (a band issues the same few shapes over and over).
#define TB_PLANS 4096
struct TbPlan { int W, rows, K, kind, mix, ns, bt, hy; };
static TbPlan g_plan[TB_PLANS];
static void tb_launch(TbTile p, int K, int kind, int mix, cudaStream_t st) {
    const int rows = p.ob - p.oa;
    if (rows <= 0) return;
    unsigned hsh = ((unsigned)p.W * 2654435761u) ^ ((unsigned)rows * 40503u) ^ (unsigned)(K * 8 + kind * 2 + mix);
    TbPlan* c = &g_plan[hsh % TB_PLANS];
    for (int probe = 0; probe < 8; ++probe, c = &g_plan[(hsh + probe + 1) % TB_PLANS]) {
        if (c->W == 0 || (c->W == p.W && c->rows == rows && c->K == K && c->kind == kind && c->mix == mix)) break;
    }
    if (!(c->W == p.W && c->rows == rows && c->K == K && c->kind == kind && c->mix == mix)) {
        c->W = p.W; c->rows = rows; c->K = K; c->kind = kind; c->mix = mix;
        tb_plan(p.W, rows, K, kind, mix, &c->ns, &c->bt, &c->hy);
    }
    const TbPlan& pl = *c;
    p.hy = pl.hy;
    p.wo = (p.W + pl.ns - 1) / pl.ns;
    dim3 grd(pl.ns, (rows + pl.hy - 1) / pl.hy);
    tb_fn_ready(K, kind, mix)<<<grd, pl.bt, tb_smem(K, pl.bt), st>>>(p);
}

// `steps` steps on the whole periodic grid, K steps per launch, ping-ponging between a and b.
// Returns 0 if the result is in a, 1 if in b.
EXPORT int lf_tb_stencil(double* a, double* b, int H, int W, int steps, double dt, int K, int mix,
                         cudaStream_t st) {
    if (K < 1) K = 1;
    if (K > TB_KMAX) K = TB_KMAX;
    int which = 0;
    double* src = a;
    double* dst = b;
    for (int s0 = 0; s0 < steps; s0 += K) {
        const int k = steps - s0 < K ? steps - s0 : K;
        TbTile p = {};
        p.src = src; p.dst = dst; p.H = H; p.W = W; p.s0 = s0; p.dt = dt;
        p.off = 2 * k; p.ib0 = -(1 << 29); p.ie0 = 1 << 29; p.oa = 0; p.ob = H;
        tb_launch(p, k, 0, mix, st);
        double* t = src; src = dst; dst = t;
        which ^= 1;
    }
    return which;
}

// ---------------------------------------------------------------------------
// 1b. Time-skewed row bands, used to overlap H2D / stencil / D2H without redundant work.
// Rows are split into bands [b0, b0+h). At step s:
//   T0 (band 0 minus a triangle): rows [s, h - s)
//   P_b (b >= 1, parallelogram):  rows [b0 - s, b0 + h - s)
//   R0 (the triangle, done last): rows [-s, s) (mod H)
// A step-s row needs rows r-1, r, r+1 of step s-1. Inside a region they are its own; at its
// lower edge P_b needs the two top rows of band b-1 at every step, and R0 needs those of the
// last band plus the two bottom rows of T0. Each region therefore saves those rows for every
// step in a frontier buffer (ft: top rows, one buffer per band; fh: T0's bottom rows)
// and its successor reads them from there, so the main buffers only ever hold a region's own
// rows. Launch c of a region reads X_c and writes X_{c+1} (X_0 = G0 holds the input, X
// alternates G0 / G1); writes stay inside rows [b0 - S, b0 + h), so they never touch the final
// rows of an earlier band (still being copied out) nor the input rows of a later band (still
// being copied in). Requires h >= 2S + 2. Every cell is computed once, with the same expression
// and inputs as the full-grid loop, so the result is bitwise identical. The result is in
// X_{ceil(S/K)}. Final rows: T0 -> [S, h-S), P_b -> [b0-S, b0+h-S), R0 -> [-S, S).
// kind: 0 = T0, 1 = P_b, 2 = R0. ft_in / ft_out / fh: (S + 1) x 2 x W doubles each.
// Bands may run concurrently on different streams: launch c of band b only needs launch c of
// band b-1 (its frontier rows up to step c K), so it waits on that launch's event and records
// its own; R0 launch c waits on launch c of band 0 and of the last band. A band never gets ahead
// of the one below it, so it stays at least one launch (K steps) behind, and the rows they read
// and write stay disjoint: launch c of band b writes rows below b0 + h - cK - K, and band b+1, at
// most at launch c - 1, reads and writes rows from b0 + h - cK up. Each band needs its own ft
// buffer. `band` = b (kind 0, 1) or -1 (R0), `nbands` = B.
// ---------------------------------------------------------------------------
static cudaEvent_t* g_ev = nullptr;              // [band][launch]
static int g_ev_n = 0, g_ev_stride = 0;
static cudaEvent_t* tb_events(int nbands, int nl) {
    if (nl > g_ev_stride || nbands * g_ev_stride > g_ev_n) {
        for (int j = 0; j < g_ev_n; ++j) cudaEventDestroy(g_ev[j]);   // released once complete
        delete[] g_ev;
        g_ev_stride = nl > g_ev_stride ? nl : g_ev_stride;
        g_ev_n = nbands * g_ev_stride;
        g_ev = new cudaEvent_t[g_ev_n];
        for (int j = 0; j < g_ev_n; ++j) cudaEventCreateWithFlags(&g_ev[j], cudaEventDisableTiming);
    }
    return g_ev;
}

EXPORT void lf_tb_band(double* G0, double* G1, const double* ft_in, double* ft_out, double* fh,
                       int H, int W, int kind, int b0, int h, int S, double dt, int K, int mix,
                       int band, int nbands, cudaStream_t st) {
    if (K < 1) K = 1;
    if (K > TB_KMAX) K = TB_KMAX;
    const int nl = (S + K - 1) / K;
    if (kind == 0 && band == 0) tb_events(nbands, nl);
    cudaEvent_t* ev = g_ev;
    const int str = g_ev_stride;
    int c = 0;
    for (int s0 = 0; s0 < S; s0 += K, ++c) {
        const int k = S - s0 < K ? S - s0 : K;
        TbTile p = {};
        p.src = (c & 1) ? G1 : G0;
        p.dst = (c & 1) ? G0 : G1;
        p.H = H; p.W = W; p.s0 = s0; p.dt = dt;
        // level t holds row off + i - 2t; valid iterations [ib0 + DB t, ie0 + DE t) (TbKind)
        if (kind == 0) {            // T0: rows [s, h - s)
            p.off = -s0; p.ib0 = 2 * s0; p.ie0 = h; p.oa = p.ib0 + 3 * k; p.ob = p.ie0 + k;
            p.ft_out = ft_out; p.fh_out = fh;
        } else if (kind == 1) {     // P_b: rows [b0 - s, b0 + h - s)
            p.off = b0 - s0; p.ib0 = 0; p.ie0 = h; p.oa = k; p.ob = h + k;
            p.ft_in = ft_in; p.ft_out = ft_out;
            cudaStreamWaitEvent(st, ev[(band - 1) * str + c], 0);
        } else {                    // R0: rows [-s, s)
            p.off = -s0; p.ib0 = 0; p.ie0 = 2 * s0; p.oa = k; p.ob = p.ie0 + 3 * k;
            p.ft_in = ft_in; p.fh_in = fh;
            cudaStreamWaitEvent(st, ev[c], 0);
            cudaStreamWaitEvent(st, ev[(nbands - 1) * str + c], 0);
        }
        tb_launch(p, k, kind + 1, mix, st);
        if (kind != 2) cudaEventRecord(ev[band * str + c], st);
        if (c == 0) cudaStreamQuery(st);           // submit now: the driver may otherwise hold
    }                                              // the work until the next blocking call
    cudaStreamQuery(st);
}

// Whether the FP32 reaction path keeps the worst-case grid error <= 5e-7 (bound derived above).
EXPORT int lf_mix_ok(int steps, double dt) {
    if (!(dt >= 0.0 && dt <= 1.0) || steps <= 0) return 0;
    const double amp = (pow(1.0 + 0.05 * dt, (double)steps) - 1.0) / 0.05;
    return 2.0e-8 * amp <= 5e-7;
}

// ---------------------------------------------------------------------------
// 1c. One FP64 step per launch over the whole grid. Faster than 1a for small grids, where a
// K-step launch has too few blocks to keep the SMs busy. Same cell_update, same bits.
// ---------------------------------------------------------------------------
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
