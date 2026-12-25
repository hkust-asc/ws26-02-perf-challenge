#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace osoo {

static constexpr int MAX_TOP_PER_ROW = 4096;
static constexpr int DEV_RECOMP_MAX = 512;
static constexpr int RECOMP_MAX_PARTIALS = 2048;
static constexpr int OPS_SMEM_RESERVE = 1024;
static constexpr int OPS_BIG_THREADS = 1024;
static constexpr int OPS_SMALL_THREADS = 512;

struct TopEntry {
    uint32_t col;
};

struct AttnStats {
    double max_abs_p;
    double max_energy;
    int all_finite;
    int need_engine2;
};

struct Ozaki4Stats {
    double max_q_norm;
    double max_p_norm;
    double max_q_rem;
    double max_p_rem;
    double max_q1_norm;
    double max_p1_norm;
    double max_q2_norm;
    double max_p2_norm;
    double max_abs_p;
    double trunc_S_bound;
    double f32ulp_S_bound;
    double err_S_bound;
    double shift_delta;
    int all_finite;
    int ok;
};

struct FlashPrep {
    double gmax;
    int flag;  // bit0: use ONLINE, bit1: non-finite -> Engine2
    int pad;
};

__device__ __forceinline__ double warp_reduce_sum(double v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_max(double v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = fmax(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void atomicMaxDoublePos(double* addr, double val) {
    if (!(val > 0.0) || !isfinite(val)) return;
    unsigned long long* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *uaddr;
    unsigned long long assumed;
    const unsigned long long nval = __double_as_longlong(val);
    while (nval > old) {
        assumed = old;
        old = atomicCAS(uaddr, assumed, nval);
        if (old == assumed) break;
    }
}

__device__ __forceinline__ double exp_upper_bound(double x) {
    if (x < -700.0) return 1e-300;
    const double y = x * 1.4426950408889634074;
    int k = static_cast<int>(y);
    if (static_cast<double>(k) > y) --k;
    int e = k + 1;
    if (e > 1023) e = 1023;
    unsigned long long bits = static_cast<unsigned long long>(e + 1023) << 52;
    return __longlong_as_double(static_cast<long long>(bits));
}

__global__ void osoo_init_attn_stats_kernel(AttnStats* out) {
    out->max_abs_p = 0.0;
    out->max_energy = 0.0;
    out->all_finite = 1;
    out->need_engine2 = 0;
}

__global__ void osoo_init_oz4_stats_kernel(Ozaki4Stats* out) {
    out->max_q_norm = 0.0;
    out->max_p_norm = 0.0;
    out->max_q_rem = 0.0;
    out->max_p_rem = 0.0;
    out->max_q1_norm = 0.0;
    out->max_p1_norm = 0.0;
    out->max_q2_norm = 0.0;
    out->max_p2_norm = 0.0;
    out->max_abs_p = 0.0;
    out->trunc_S_bound = 0.0;
    out->f32ulp_S_bound = 0.0;
    out->err_S_bound = 0.0;
    out->shift_delta = 0.0;
    out->all_finite = 1;
    out->ok = 0;
}

__global__ void osoo_finalize_oz4_stats_kernel(Ozaki4Stats* oz) {
    const double trunc =
        oz->max_q1_norm * oz->max_p2_norm +
        oz->max_q2_norm * oz->max_p1_norm +
        oz->max_q2_norm * oz->max_p2_norm +
        oz->max_q_rem * (oz->max_p_norm + oz->max_p_rem) +
        oz->max_q_norm * oz->max_p_rem;
    const double ulp = 0.5 * 1.1920928955078125e-7 * oz->max_q_norm * oz->max_p_norm;
    const double err = trunc + ulp;
    const bool ok = (oz->all_finite != 0) && (oz->max_abs_p <= 16.0) &&
                    isfinite(err) && (trunc <= 1.2e-4);
    oz->trunc_S_bound = trunc;
    oz->f32ulp_S_bound = ulp;
    oz->err_S_bound = err;
    oz->shift_delta = ok ? fmin(1.0, 1.05 * err) : 0.0;
    oz->ok = ok ? 1 : 0;
}

// -----------------------------------------------------------------------------
// Engine 1: 30-Bit 3-Slice Dyadic Fixed-Point Ozaki (K = 6 * D_pad)
//   S_max is an exact power of two (512 for D <= 255, 256 for D == 256), so
//   inv2S = 1/(2*S_max) is a pure exponent shift -> 0.0 FP16 slot rounding!
//   Stores os[row] = lmax / S_max (exact power-of-2 shift) so sq[r]*sp[j] folds
//   1/S_max^2 directly for osoo_splitsm_2plane_kernel, plus per-row q_norm /
//   q_rem / q1_norm / q2_norm for tight per-row Cauchy-Schwarz certification.
// -----------------------------------------------------------------------------
__global__ void osoo_prep_oz6_kernel(
    const double* __restrict__ Q,
    const double* __restrict__ P,
    int N,
    int N_pad,
    int D,
    int D_pad,
    double S_max,
    half* __restrict__ Q6,
    half* __restrict__ P6,
    half* __restrict__ Ph_raw,
    half* __restrict__ Pl_raw,
    double* __restrict__ sq,
    double* __restrict__ sp,
    double* __restrict__ q_norm_out,
    double* __restrict__ q_rem_out,
    double* __restrict__ q1_out,
    double* __restrict__ q2_out,
    Ozaki4Stats* __restrict__ stats,
    int q0,
    int qb,
    int p0,
    int pb) {
    const int wid_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid_global >= qb + pb) return;

    const bool is_p = (wid_global >= qb);
    const int row = is_p ? (p0 + wid_global - qb) : (q0 + wid_global);
    const int stride6 = 6 * D_pad;
    half* dst = (is_p ? P6 : Q6) + static_cast<size_t>(row) * stride6;
    double* os = is_p ? sp : sq;
    const half z = __float2half(0.0f);

    if (row >= N) {
        for (int d = lane; d < stride6; d += 32) dst[d] = z;
        if (is_p) {
            half* ph = Ph_raw + static_cast<size_t>(row) * D_pad;
            half* pl = Pl_raw + static_cast<size_t>(row) * D_pad;
            for (int d = lane; d < D_pad; d += 32) {
                ph[d] = z;
                pl[d] = z;
            }
        }
        if (lane == 0) {
            os[row] = 0.0;
            if (!is_p) {
                q_norm_out[row] = 0.0;
                q_rem_out[row] = 0.0;
                q1_out[row] = 0.0;
                q2_out[row] = 0.0;
            }
        }
        return;
    }

    const double* src = (is_p ? P : Q) + static_cast<size_t>(row) * D;
    half* ph = is_p ? (Ph_raw + static_cast<size_t>(row) * D_pad) : nullptr;
    half* pl = is_p ? (Pl_raw + static_cast<size_t>(row) * D_pad) : nullptr;

    double lmax = 0.0;
    double lnorm2 = 0.0;
    int lfin = 1;
    for (int d = lane; d < D; d += 32) {
        const double v = src[d];
        if (is_p) {
            const half h = __float2half(static_cast<float>(v));
            const double rem_raw = (v - static_cast<double>(__half2float(h))) * 2048.0;
            ph[d] = h;
            pl[d] = __float2half(static_cast<float>(rem_raw));
        }
        if (!isfinite(v)) {
            lfin = 0;
        } else {
            lmax = fmax(lmax, fabs(v));
            lnorm2 += v * v;
        }
    }
    if (is_p) {
        for (int d = D + lane; d < D_pad; d += 32) {
            ph[d] = z;
            pl[d] = z;
        }
    }
    lmax = warp_reduce_max(lmax);
    lnorm2 = warp_reduce_sum(lnorm2);
    lfin = __all_sync(0xffffffffu, lfin);

    if (!lfin || lmax == 0.0) {
        for (int d = lane; d < stride6; d += 32) dst[d] = z;
        if (!lfin && is_p) {
            for (int d = lane; d < D_pad; d += 32) {
                ph[d] = z;
                pl[d] = z;
            }
        }
        if (lane == 0) {
            os[row] = 0.0;
            if (!is_p) {
                q_norm_out[row] = 0.0;
                q_rem_out[row] = 0.0;
                q1_out[row] = 0.0;
                q2_out[row] = 0.0;
            }
            if (!lfin) atomicAnd(&stats->all_finite, 0);
        }
        return;
    }

    const double twoS = 2.0 * S_max;
    const double invS = 1.0 / S_max;
    const double inv2S = 1.0 / twoS;
    const double invS_2S = invS * inv2S;
    const double invS_2S2 = invS_2S * inv2S;
    const double inv_lmax = 1.0 / lmax;

    double lrem2 = 0.0;
    double l1_2 = 0.0;
    double l2_2 = 0.0;

    for (int d = lane; d < D_pad; d += 32) {
        if (d < D) {
            const double v = src[d] * inv_lmax;
            const double r0 = v * S_max;
            const double s0 = rint(r0);
            const double r1 = (r0 - s0) * twoS;
            const double s1 = rint(r1);
            const double r2 = (r1 - s1) * twoS;
            const double s2 = rint(r2);
            const double rem = (r2 - s2) * invS_2S2;

            const half h0 = __float2half(static_cast<float>(s0));
            const half h1 = __float2half(static_cast<float>(s1));
            if (!is_p) {
                const half h0s = __float2half(static_cast<float>(s0 * inv2S));
                const half h1s = __float2half(static_cast<float>(s1 * inv2S));
                const half h2s = __float2half(static_cast<float>(s2 * inv2S));
                dst[0 * D_pad + d] = h0s;
                dst[1 * D_pad + d] = h1s;
                dst[2 * D_pad + d] = h0s;
                dst[3 * D_pad + d] = h1s;
                dst[4 * D_pad + d] = h2s;
                dst[5 * D_pad + d] = h0;
            } else {
                dst[0 * D_pad + d] = h1;
                dst[1 * D_pad + d] = h0;
                dst[2 * D_pad + d] = __float2half(static_cast<float>(s2 * inv2S));
                dst[3 * D_pad + d] = __float2half(static_cast<float>(s1 * inv2S));
                dst[4 * D_pad + d] = __float2half(static_cast<float>(s0 * inv2S));
                dst[5 * D_pad + d] = h0;
            }
            const double t1 = s1 * invS_2S;
            const double t2 = s2 * invS_2S2;
            lrem2 += rem * rem;
            l1_2 += t1 * t1;
            l2_2 += t2 * t2;
        } else {
            #pragma unroll
            for (int k = 0; k < 6; ++k) dst[k * D_pad + d] = z;
        }
    }
    lrem2 = warp_reduce_sum(lrem2);
    l1_2 = warp_reduce_sum(l1_2);
    l2_2 = warp_reduce_sum(l2_2);

    if (lane == 0) {
        os[row] = lmax * invS;  // folds 1/S_max into sq[r] and sp[j] bit-exactly!
        const double rn = sqrt(lnorm2);
        const double rr = lmax * sqrt(lrem2);
        const double r1n = lmax * sqrt(l1_2);
        const double r2n = lmax * sqrt(l2_2);
        if (is_p) {
            atomicMaxDoublePos(&stats->max_abs_p, lmax);
            atomicMaxDoublePos(&stats->max_p_norm, rn);
            atomicMaxDoublePos(&stats->max_p_rem, rr);
            atomicMaxDoublePos(&stats->max_p1_norm, r1n);
            atomicMaxDoublePos(&stats->max_p2_norm, r2n);
        } else {
            q_norm_out[row] = rn;
            q_rem_out[row] = rr;
            q1_out[row] = r1n;
            q2_out[row] = r2n;
            atomicMaxDoublePos(&stats->max_q_norm, rn);
            atomicMaxDoublePos(&stats->max_q_rem, rr);
            atomicMaxDoublePos(&stats->max_q1_norm, r1n);
            atomicMaxDoublePos(&stats->max_q2_norm, r2n);
        }
    }
}

// -----------------------------------------------------------------------------
// 2-Plane Streaming Split-U Softmax (single HBM read of d_S, zero mid-attention host sync!)
// Splits a = exp(d + thr_u) into A_tail_h + 2^-12 * A_tail_l (24-bit tail mantissa),
// with drop_lim = -38.0f (exp(-38) = 3.14e-17).
// -----------------------------------------------------------------------------
template <int THREADS>
__global__ __launch_bounds__(THREADS)
void osoo_splitsm_2plane_kernel(
    const float* __restrict__ S,
    const double* __restrict__ sq,
    const double* __restrict__ sp,
    const Ozaki4Stats* __restrict__ oz_stats,
    int row0,
    int bs,
    int N,
    int N_pad,
    float thr_u,
    half* __restrict__ A_tail_h,
    half* __restrict__ A_tail_l,
    TopEntry* __restrict__ top_entries,
    uint32_t* __restrict__ top_cnt,
    double* __restrict__ row_sum_out,
    double* __restrict__ tail_frac_out,
    double* __restrict__ drop_bound_out,
    int* __restrict__ ovf_flag,
    double* __restrict__ row_max_out,
    int cache_vec) {
    if (!oz_stats->ok) return;
    extern __shared__ float ops_cache[];

    const int r = blockIdx.x;
    if (r >= bs) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = THREADS >> 5;
    const double sq_r = sq[row0 + r];
    const double shift_delta = oz_stats->shift_delta;
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(N_pad);
    const float* srow = S + row_off;
    const float4* s_v = reinterpret_cast<const float4*>(srow);
    float4* cache_v = reinterpret_cast<float4*>(ops_cache);
    uint2* out_h_v = reinterpret_cast<uint2*>(A_tail_h + row_off);
    uint2* out_l_v = reinterpret_cast<uint2*>(A_tail_l + row_off);
    const double2* sp_v = reinterpret_cast<const double2*>(sp);

    __shared__ double sm_l[nwarps];
    __shared__ double sm_t[nwarps];
    __shared__ double sm_d[nwarps];
    __shared__ double sh_max;
    __shared__ uint32_t sh_cnt;
    __shared__ int sh_ovf;
    if (tid == 0) { sh_cnt = 0; sh_ovf = 0; }

    const int vec_n = N >> 2;
    const int vec_iters = (vec_n + THREADS - 1) / THREADS;
    const int cache_n = (cache_vec < vec_n) ? cache_vec : vec_n;

    double lmax0 = -INFINITY, lmax1 = -INFINITY, lmax2 = -INFINITY, lmax3 = -INFINITY;
    #pragma unroll 2
    for (int it = 0; it < vec_iters; ++it) {
        const int jv = tid + it * THREADS;
        if (jv < vec_n) {
            const int j = jv << 2;
            const float4 h = __ldg(s_v + jv);
            const double2 sa = __ldg(sp_v + (j >> 1));
            const double2 sb = __ldg(sp_v + (j >> 1) + 1);
            const double s0 = static_cast<double>(h.x) * (sq_r * sa.x);
            const double s1 = static_cast<double>(h.y) * (sq_r * sa.y);
            const double s2 = static_cast<double>(h.z) * (sq_r * sb.x);
            const double s3 = static_cast<double>(h.w) * (sq_r * sb.y);
            lmax0 = fmax(lmax0, s0);
            lmax1 = fmax(lmax1, s1);
            lmax2 = fmax(lmax2, s2);
            lmax3 = fmax(lmax3, s3);
            if (jv < cache_n) {
                float4 p;
                p.x = static_cast<float>(s0);
                p.y = static_cast<float>(s1);
                p.z = static_cast<float>(s2);
                p.w = static_cast<float>(s3);
                cache_v[jv] = p;
            }
        }
    }
    for (int j = (vec_n << 2) + tid; j < N; j += THREADS) {
        lmax0 = fmax(lmax0, static_cast<double>(__ldg(srow + j)) * (sq_r * __ldg(sp + j)));
    }
    double lmax = warp_reduce_max(fmax(fmax(lmax0, lmax1), fmax(lmax2, lmax3)));
    if (lane == 0) sm_l[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? sm_l[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) { sh_max = v; row_max_out[r] = v; }
    }
    __syncthreads();

    const double shift = sh_max + shift_delta;
    const float drop_lim = -(thr_u + 16.0f);
    const half z = __float2half(0.0f);
    TopEntry* my_top = top_entries + static_cast<size_t>(r) * MAX_TOP_PER_ROW;
    double lsum_top = 0.0;
    double lsum_tail = 0.0;
    double lsum_drop = 0.0;

    #pragma unroll 2
    for (int it = 0; it < vec_iters; ++it) {
        const int jv = tid + it * THREADS;
        uint32_t hit_mask = 0u;
        if (jv < vec_n) {
            const int j = jv << 2;
            float4 h;
            if (jv < cache_n) {
                h = cache_v[jv];
            } else {
                const float4 raw = __ldg(s_v + jv);
                const double2 sa = __ldg(sp_v + (j >> 1));
                const double2 sb = __ldg(sp_v + (j >> 1) + 1);
                h.x = static_cast<float>(static_cast<double>(raw.x) * (sq_r * sa.x));
                h.y = static_cast<float>(static_cast<double>(raw.y) * (sq_r * sa.y));
                h.z = static_cast<float>(static_cast<double>(raw.z) * (sq_r * sb.x));
                h.w = static_cast<float>(static_cast<double>(raw.w) * (sq_r * sb.y));
            }
            const float hv[4] = {h.x, h.y, h.z, h.w};
            half ah[4], al[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const double s = static_cast<double>(hv[k]);
                const float d = static_cast<float>(s - shift);
                if (!(d <= 30.0f)) {
                    sh_ovf = 1;
                    ah[k] = z;
                    al[k] = z;
                } else if (d >= -thr_u) {
                    lsum_top += static_cast<double>(expf(d));
                    hit_mask |= (1u << k);
                    ah[k] = z;
                    al[k] = z;
                } else if (d < drop_lim) {
                    lsum_drop += exp_upper_bound(s - shift);
                    ah[k] = z;
                    al[k] = z;
                } else {
                    const float a = __expf(d + thr_u);
                    lsum_tail += static_cast<double>(a);
                    const half hh = __float2half(a);
                    ah[k] = hh;
                    al[k] = __float2half((a - __half2float(hh)) * 4096.0f);
                }
            }
            const half2 h01 = __halves2half2(ah[0], ah[1]);
            const half2 h23 = __halves2half2(ah[2], ah[3]);
            uint2 pkh;
            pkh.x = *reinterpret_cast<const uint32_t*>(&h01);
            pkh.y = *reinterpret_cast<const uint32_t*>(&h23);
            out_h_v[jv] = pkh;

            const half2 l01 = __halves2half2(al[0], al[1]);
            const half2 l23 = __halves2half2(al[2], al[3]);
            uint2 pkl;
            pkl.x = *reinterpret_cast<const uint32_t*>(&l01);
            pkl.y = *reinterpret_cast<const uint32_t*>(&l23);
            out_l_v[jv] = pkl;
        }
        const int nhit = __popc(hit_mask);
        if (__any_sync(0xffffffffu, nhit > 0)) {
            int w_scan = nhit;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, w_scan, off);
                if (lane >= off) w_scan += n;
            }
            const int w_tot = __shfl_sync(0xffffffffu, w_scan, 31);
            uint32_t w_base = 0;
            if (lane == 0) w_base = atomicAdd(&sh_cnt, static_cast<uint32_t>(w_tot));
            w_base = __shfl_sync(0xffffffffu, w_base, 0);
            uint32_t out_p = w_base + static_cast<uint32_t>(w_scan - nhit);
            const int j_base = jv << 2;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (hit_mask & (1u << k)) {
                    if (out_p < MAX_TOP_PER_ROW) my_top[out_p] = {static_cast<uint32_t>(j_base + k)};
                    ++out_p;
                }
            }
        }
    }

    for (int j = (vec_n << 2) + tid; j < N_pad; j += THREADS) {
        half ah = z;
        half al = z;
        if (j < N) {
            const double s = static_cast<double>(__ldg(srow + j)) * (sq_r * __ldg(sp + j));
            const float d = static_cast<float>(s - shift);
            if (!(d <= 30.0f)) {
                sh_ovf = 1;
            } else if (d >= -thr_u) {
                lsum_top += static_cast<double>(expf(d));
                uint32_t p = atomicAdd(&sh_cnt, 1u);
                if (p < MAX_TOP_PER_ROW) my_top[p] = {static_cast<uint32_t>(j)};
            } else if (d < drop_lim) {
                lsum_drop += exp_upper_bound(s - shift);
            } else {
                const float a = __expf(d + thr_u);
                lsum_tail += static_cast<double>(a);
                ah = __float2half(a);
                al = __float2half((a - __half2float(ah)) * 4096.0f);
            }
        }
        A_tail_h[row_off + j] = ah;
        A_tail_l[row_off + j] = al;
    }

    const double tail_scale_d = exp(-static_cast<double>(thr_u));
    double lsum = warp_reduce_sum(lsum_top + lsum_tail * tail_scale_d);
    double tsum = warp_reduce_sum(lsum_tail * tail_scale_d);
    double dsum = warp_reduce_sum(lsum_drop);
    if (lane == 0) { sm_l[wid] = lsum; sm_t[wid] = tsum; sm_d[wid] = dsum; }
    __syncthreads();
    if (tid == 0 && sh_ovf) atomicExch(ovf_flag, 1);
    if (wid == 0) {
        double v = warp_reduce_sum((lane < nwarps) ? sm_l[lane] : 0.0);
        double tv = warp_reduce_sum((lane < nwarps) ? sm_t[lane] : 0.0);
        double dv = warp_reduce_sum((lane < nwarps) ? sm_d[lane] : 0.0);
        if (lane == 0) {
            row_sum_out[r] = v;
            tail_frac_out[r] = (v > 0.0) ? (tv / v) : 0.0;
            drop_bound_out[r] = dv;
            top_cnt[r] = sh_cnt;  // uncapped true count for per-row top_trunc check
        }
    }
}

// -----------------------------------------------------------------------------
// Sparse Exact FP64 Top Dots + Fused [Ph|Pl] Chunk Reduction + Guard + Stats
// Reads cell occupancy directly from GPU hash table (d_ht_cnt[d_row_slot[r]])!
// -----------------------------------------------------------------------------
__global__ void osoo_sparse_u_top_kernel(
    const double* __restrict__ P_d,
    const double* __restrict__ Q_d,
    const float* __restrict__ U_main_chunks,  // [n_chunks, bs, D_pad]
    const float* __restrict__ U_corr,         // [bs, D_pad]
    const TopEntry* __restrict__ top_entries,
    const uint32_t* __restrict__ top_cnt,
    const double* __restrict__ row_sum,
    const double* __restrict__ tail_frac,
    const double* __restrict__ drop_bound,
    const double* __restrict__ row_max,
    const double* __restrict__ q_norm,
    const double* __restrict__ q_rem,
    const double* __restrict__ q1_norm,
    const double* __restrict__ q2_norm,
    const Ozaki4Stats* __restrict__ oz_stats,
    double tail_scale,
    double tail_err_coeff,
    double guard_thr,
    double rel_tol_e,
    int n_chunks,
    long long chunk_stride,  // bs * D_pad
    double* __restrict__ energy,
    int* __restrict__ flag_idx,
    int* __restrict__ flag_cnt,
    uint8_t* __restrict__ row_exact,
    const uint32_t* __restrict__ row_slot,
    const int* __restrict__ ht_cnt,
    AttnStats* __restrict__ attn_stats,
    int row0,
    int N_total,
    int bs,
    int D,
    int D_pad) {
    if (!oz_stats->ok) return;
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= bs) return;

    const uint32_t cnt_true = top_cnt[r];
    const uint32_t cnt = min(cnt_true, static_cast<uint32_t>(MAX_TOP_PER_ROW));
    const bool top_trunc = (cnt_true > static_cast<uint32_t>(MAX_TOP_PER_ROW));
    const TopEntry* my_top = top_entries + static_cast<size_t>(r) * MAX_TOP_PER_ROW;
    double u0x = 0.0, u0y = 0.0, u0z = 0.0, u0w = 0.0;
    double u1x = 0.0, u1y = 0.0, u1z = 0.0, u1w = 0.0;
    const bool has0 = (lane * 4 < D_pad);
    const bool has1 = (D_pad > 128) && ((lane + 32) * 4 < D_pad);
    const bool p_aligned = ((D & 3) == 0) && ((reinterpret_cast<uintptr_t>(P_d) & 15u) == 0);
    const double* qrow = Q_d + static_cast<size_t>(row0 + r) * D;
    const double shift = row_max[r] + oz_stats->shift_delta;
    double top_sum = 0.0;

    if (D_pad <= 128) {
        const int lh = lane & 15;
        const int hi = lane >> 4;
        const int d0c = lh * 4;
        const int d1c = 64 + lh * 4;
        double qc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        if (d0c < D_pad) {
            if (p_aligned && d0c + 3 < D) {
                double2 a = __ldg(reinterpret_cast<const double2*>(qrow + d0c));
                double2 b = __ldg(reinterpret_cast<const double2*>(qrow + d0c + 2));
                qc[0][0] = a.x; qc[0][1] = a.y; qc[0][2] = b.x; qc[0][3] = b.y;
            } else {
                for (int j = 0; j < 4; ++j) if (d0c + j < D) qc[0][j] = __ldg(qrow + d0c + j);
            }
        }
        if (d1c < D_pad) {
            if (p_aligned && d1c + 3 < D) {
                double2 a = __ldg(reinterpret_cast<const double2*>(qrow + d1c));
                double2 b = __ldg(reinterpret_cast<const double2*>(qrow + d1c + 2));
                qc[1][0] = a.x; qc[1][1] = a.y; qc[1][2] = b.x; qc[1][3] = b.y;
            } else {
                for (int j = 0; j < 4; ++j) if (d1c + j < D) qc[1][j] = __ldg(qrow + d1c + j);
            }
        }
        double ua[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

        for (uint32_t base = 0; base < cnt; base += 32) {
            const uint32_t rem = min(32u, cnt - base);
            const uint32_t mc = (lane < rem) ? my_top[base + lane].col : 0u;
            for (uint32_t k = 0; k < rem; k += 2) {
                const bool active = (k + static_cast<uint32_t>(hi)) < rem;
                const uint32_t sidx = active ? (k + static_cast<uint32_t>(hi)) : 0u;
                const uint32_t col = __shfl_sync(0xffffffffu, mc, sidx);
                const double* prow = P_d + static_cast<size_t>(col) * D;
                double pc[2][4];
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int d0 = (c == 0) ? d0c : d1c;
                    pc[c][0] = 0.0; pc[c][1] = 0.0; pc[c][2] = 0.0; pc[c][3] = 0.0;
                    if (d0 < D_pad) {
                        if (p_aligned && d0 + 3 < D) {
                            double2 a = __ldg(reinterpret_cast<const double2*>(prow + d0));
                            double2 b = __ldg(reinterpret_cast<const double2*>(prow + d0 + 2));
                            pc[c][0] = a.x; pc[c][1] = a.y; pc[c][2] = b.x; pc[c][3] = b.y;
                        } else {
                            for (int j = 0; j < 4; ++j) if (d0 + j < D) pc[c][j] = __ldg(prow + d0 + j);
                        }
                    }
                }
                double dot = 0.0;
                #pragma unroll
                for (int c = 0; c < 2; ++c)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) dot = fma(qc[c][j], pc[c][j], dot);
                dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                double wd = 0.0;
                if (active && lh == 0) wd = exp(dot - shift);
                wd = __shfl_sync(0xffffffffu, wd, static_cast<unsigned>(lane & 16));
                if (!active) wd = 0.0;
                if (lh == 0) top_sum += wd;
                if (active) {
                    #pragma unroll
                    for (int c = 0; c < 2; ++c)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) ua[c][j] = fma(wd, pc[c][j], ua[c][j]);
                }
            }
        }
        top_sum = warp_reduce_sum(top_sum);
        const bool ep_hi = (lane & 16) != 0;
        const int src0 = lh;
        const int src1 = lh + 16;
        double re[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            double a0 = __shfl_sync(0xffffffffu, ua[0][j], src0);
            double a1 = __shfl_sync(0xffffffffu, ua[1][j], src0);
            double b0 = __shfl_sync(0xffffffffu, ua[0][j], src1);
            double b1 = __shfl_sync(0xffffffffu, ua[1][j], src1);
            re[j] = ep_hi ? (a1 + b1) : (a0 + b0);
        }
        if (has0) { u0x = re[0]; u0y = re[1]; u0z = re[2]; u0w = re[3]; }
    } else {
        double q0[4] = {0, 0, 0, 0}, q1[4] = {0, 0, 0, 0};
        if (has0) {
            int d0 = lane * 4;
            for (int j = 0; j < 4; ++j) if (d0 + j < D) q0[j] = __ldg(qrow + d0 + j);
        }
        if (has1) {
            int d0 = (lane + 32) * 4;
            for (int j = 0; j < 4; ++j) if (d0 + j < D) q1[j] = __ldg(qrow + d0 + j);
        }
        for (uint32_t base = 0; base < cnt; base += 32) {
            const uint32_t rem = min(32u, cnt - base);
            const uint32_t mc = (lane < rem) ? my_top[base + lane].col : 0u;
            for (uint32_t k = 0; k < rem; ++k) {
                const uint32_t col = __shfl_sync(0xffffffffu, mc, k);
                const double* prow = P_d + static_cast<size_t>(col) * D;
                double p0[4] = {0, 0, 0, 0}, p1[4] = {0, 0, 0, 0};
                if (has0) {
                    int d0 = lane * 4;
                    for (int j = 0; j < 4; ++j) if (d0 + j < D) p0[j] = __ldg(prow + d0 + j);
                }
                if (has1) {
                    int d0 = (lane + 32) * 4;
                    for (int j = 0; j < 4; ++j) if (d0 + j < D) p1[j] = __ldg(prow + d0 + j);
                }
                double dot = q0[0] * p0[0] + q0[1] * p0[1] + q0[2] * p0[2] + q0[3] * p0[3];
                if (has1) dot += q1[0] * p1[0] + q1[1] * p1[1] + q1[2] * p1[2] + q1[3] * p1[3];
                dot = warp_reduce_sum(dot);
                const double wd = exp(dot - shift);
                if (lane == 0) top_sum += wd;
                u0x = fma(wd, p0[0], u0x); u0y = fma(wd, p0[1], u0y);
                u0z = fma(wd, p0[2], u0z); u0w = fma(wd, p0[3], u0w);
                if (has1) {
                    u1x = fma(wd, p1[0], u1x); u1y = fma(wd, p1[1], u1y);
                    u1z = fma(wd, p1[2], u1z); u1w = fma(wd, p1[3], u1w);
                }
            }
        }
        top_sum = warp_reduce_sum(top_sum);
    }

    const double qn = q_norm[row0 + r];
    const double qr = q_rem[row0 + r];
    const double q1 = q1_norm[row0 + r];
    const double q2 = q2_norm[row0 + r];
    const double max_p_norm = oz_stats->max_p_norm;
    const double max_p_rem = oz_stats->max_p_rem;
    const double max_p1 = oz_stats->max_p1_norm;
    const double max_p2 = oz_stats->max_p2_norm;
    const double score_err_row =
        q1 * max_p2 + q2 * max_p1 + q2 * max_p2 +
        qr * (max_p_norm + max_p_rem) + qn * max_p_rem +
        0.5 * 1.1920928955078125e-7 * qn * max_p_norm;

    const double rs_approx = row_sum[r];
    const double tail_sum = rs_approx * tail_frac[r];
    const double rs = top_sum + tail_sum;
    const double ref_top = rs_approx - tail_sum;
    const double mass_ref = fmax(fabs(top_sum), fabs(ref_top));
    const double mass_diff = fabs(top_sum - ref_top);
    const double mass_tol = expm1(fmax(0.0, oz_stats->err_S_bound)) * mass_ref;
    const bool mass_bad = !(mass_diff <= mass_tol);
    const double inv_rs = (rs > 0.0) ? (1.0 / rs) : 0.0;
    const double tf_exact = (rs > 0.0) ? (tail_sum / rs) : 0.0;
    const size_t row_off_u = static_cast<size_t>(r) * D_pad;

    double acc = 0.0;
    if (has0) {
        double hx = 0.0, hy = 0.0, hz = 0.0, hw = 0.0;
        for (int c = 0; c < n_chunks; ++c) {
            const float* row_ptr = U_main_chunks + static_cast<long long>(c) * chunk_stride + row_off_u;
            const float4 mh = reinterpret_cast<const float4*>(row_ptr)[lane];
            hx += static_cast<double>(mh.x); hy += static_cast<double>(mh.y);
            hz += static_cast<double>(mh.z); hw += static_cast<double>(mh.w);
        }
        const float4 uc = reinterpret_cast<const float4*>(U_corr + row_off_u)[lane];
        hx += static_cast<double>(uc.x); hy += static_cast<double>(uc.y);
        hz += static_cast<double>(uc.z); hw += static_cast<double>(uc.w);
        const int d0 = lane * 4;
        if (d0 + 0 < D) { double v = (u0x + tail_scale * hx) * inv_rs; acc += v * v; }
        if (d0 + 1 < D) { double v = (u0y + tail_scale * hy) * inv_rs; acc += v * v; }
        if (d0 + 2 < D) { double v = (u0z + tail_scale * hz) * inv_rs; acc += v * v; }
        if (d0 + 3 < D) { double v = (u0w + tail_scale * hw) * inv_rs; acc += v * v; }
    }
    if (has1) {
        double hx = 0.0, hy = 0.0, hz = 0.0, hw = 0.0;
        for (int c = 0; c < n_chunks; ++c) {
            const float* row_ptr = U_main_chunks + static_cast<long long>(c) * chunk_stride + row_off_u;
            const float4 mh = reinterpret_cast<const float4*>(row_ptr)[lane + 32];
            hx += static_cast<double>(mh.x); hy += static_cast<double>(mh.y);
            hz += static_cast<double>(mh.z); hw += static_cast<double>(mh.w);
        }
        const float4 uc = reinterpret_cast<const float4*>(U_corr + row_off_u)[lane + 32];
        hx += static_cast<double>(uc.x); hy += static_cast<double>(uc.y);
        hz += static_cast<double>(uc.z); hw += static_cast<double>(uc.w);
        const int d0 = (lane + 32) * 4;
        if (d0 + 0 < D) { double v = (u1x + tail_scale * hx) * inv_rs; acc += v * v; }
        if (d0 + 1 < D) { double v = (u1y + tail_scale * hy) * inv_rs; acc += v * v; }
        if (d0 + 2 < D) { double v = (u1z + tail_scale * hz) * inv_rs; acc += v * v; }
        if (d0 + 3 < D) { double v = (u1w + tail_scale * hw) * inv_rs; acc += v * v; }
    }
    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        energy[r] = acc;
        const double unorm = sqrt(fmax(acc, 0.0));
        const double rs_safe = (rs > 1e-300) ? rs : 1e-300;
        const double score_fac = expm1(fmax(0.0, score_err_row));
        const double drop_frac = drop_bound[r] * (1.0 + score_fac) / rs_safe;
        const double db = tf_exact * (tail_err_coeff * max_p_norm +
                                      score_fac * (max_p_norm + 2.0 * unorm)) +
                          drop_frac * (max_p_norm + 2.0 * unorm);
        const double err = 2.0 * unorm * db + db * db;
        const int cell_cnt_raw = (ht_cnt && row_slot) ? ht_cnt[row_slot[row0 + r]] : 1;
        const int cell_cnt = (cell_cnt_raw > 0) ? cell_cnt_raw : 1;
        const double tol = 1e-6 / static_cast<double>(cell_cnt) + rel_tol_e * acc;
        const bool bad_guard = !(rs > 0.0) || !isfinite(rs) || !isfinite(unorm) ||
                               !isfinite(db) || !isfinite(err);
        const bool flagged = bad_guard || top_trunc || mass_bad || !(err <= guard_thr * tol);
        if (row_exact) row_exact[row0 + r] = flagged ? 1 : 0;
        if (flagged) {
            int pos = atomicAdd(flag_cnt, 1);
            if (pos < N_total) flag_idx[pos] = row0 + r;
        } else if (attn_stats) {
            if (!isfinite(acc)) atomicAnd(&attn_stats->all_finite, 0);
            else atomicMaxDoublePos(&attn_stats->max_energy, acc);
        }
    }
}

// -----------------------------------------------------------------------------
// 2-Stage All-80-SM Device-Driven Exact FP64 Recompute (zero host sync for cnt <= 512!)
// Stage 1: 256 CTAs (8 warps/CTA) split keys into C <= 64 parallel chunks so all 80 SMs
//          stay saturated even for 1..15 flagged rows, and 8 warps share P[j] in L1!
// Stage 2: Parallel Warp-0 reduction of C <= 64 partials in exact FP64 -> energy[row].
// -----------------------------------------------------------------------------
__device__ __forceinline__ int osoo_recomp_chunks(int count) {
    const int groups = (count + 7) >> 3;
    int c = (groups > 0) ? (256 / groups) : 1;
    if (c > 64) c = 64;
    if (c < 1) c = 1;
    return c;
}

__global__ void osoo_recompute_flagged_s1_kernel(
    const double* __restrict__ P,
    const double* __restrict__ Q,
    const int* __restrict__ flag_idx,
    const int* __restrict__ flag_cnt,
    const Ozaki4Stats* __restrict__ oz_stats,
    double* __restrict__ partials,
    int N,
    int D,
    int D_pad) {
    if (oz_stats && !oz_stats->ok) return;
    const int count = *flag_cnt;
    if (count <= 0 || count > DEV_RECOMP_MAX) return;
    const int C = osoo_recomp_chunks(count);
    const int groups = (count + 7) >> 3;
    const int task = blockIdx.x;
    if (task >= groups * C) return;

    const int group = task / C;
    const int ch = task - group * C;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pos = (group << 3) + wid;
    if (pos >= count) return;
    const int row = flag_idx[pos];
    if (row < 0 || row >= N) return;

    const int jb = static_cast<int>((static_cast<long long>(N) * ch) / C);
    const int je = static_cast<int>((static_cast<long long>(N) * (ch + 1)) / C);
    const double* qrow = Q + static_cast<size_t>(row) * D;
    const int nk = (D + 31) >> 5;
    double qv[8];
    double acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int d = lane + k * 32;
        qv[k] = (k < nk && d < D) ? qrow[d] : 0.0;
        acc[k] = 0.0;
    }

    double m = -INFINITY;
    double l = 0.0;
    for (int j = jb; j < je; ++j) {
        const double* pj = P + static_cast<size_t>(j) * D;
        double pv[8];
        double dot = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = lane + k * 32;
            const double v = (k < nk && d < D) ? __ldg(pj + d) : 0.0;
            pv[k] = v;
            if (k < nk) dot = fma(qv[k], v, dot);
        }
        dot = warp_reduce_sum(dot);
        if (dot > m) {
            double sf = 1.0;
            if (lane == 0) sf = (m == -INFINITY) ? 0.0 : exp(m - dot);
            sf = __shfl_sync(0xffffffffu, sf, 0);
            l *= sf;
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] *= sf;
            m = dot;
        }
        double w = 0.0;
        if (lane == 0) w = exp(dot - m);
        w = __shfl_sync(0xffffffffu, w, 0);
        l += w;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = fma(w, pv[k], acc[k]);
    }

    const int stride_p = D_pad + 2;
    double* dst = partials + static_cast<size_t>(pos * C + ch) * stride_p;
    if (lane == 0) {
        dst[0] = m;
        dst[1] = l;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int d = lane + k * 32;
        if (k < nk && d < D) dst[2 + d] = acc[k];
    }
}

__global__ void osoo_recompute_flagged_s2_kernel(
    const int* __restrict__ flag_idx,
    const int* __restrict__ flag_cnt,
    const Ozaki4Stats* __restrict__ oz_stats,
    const double* __restrict__ partials,
    double* __restrict__ energy,
    uint8_t* __restrict__ row_exact,
    AttnStats* __restrict__ attn_stats,
    int N,
    int D,
    int D_pad) {
    if (oz_stats && !oz_stats->ok) return;
    const int count = *flag_cnt;
    if (count <= 0 || count > DEV_RECOMP_MAX) return;
    const int pos = blockIdx.x;
    if (pos >= count) return;
    const int row = flag_idx[pos];
    if (row < 0 || row >= N) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int C = osoo_recomp_chunks(count);
    const int stride_p = D_pad + 2;
    const double* row_part = partials + static_cast<size_t>(pos * C) * stride_p;

    __shared__ double sm_sc[64];
    __shared__ double sm_red[4];
    __shared__ double sm_inv_l;

    if (wid == 0) {
        double m0 = (lane < C) ? row_part[static_cast<size_t>(lane) * stride_p] : -INFINITY;
        double m1 = (lane + 32 < C) ? row_part[static_cast<size_t>(lane + 32) * stride_p] : -INFINITY;
        double M = warp_reduce_max(fmax(m0, m1));
        double sc0 = (lane < C && m0 > -INFINITY) ? exp(m0 - M) : 0.0;
        double sc1 = (lane + 32 < C && m1 > -INFINITY) ? exp(m1 - M) : 0.0;
        if (lane < C) sm_sc[lane] = sc0;
        if (lane + 32 < C) sm_sc[lane + 32] = sc1;
        double l0 = (lane < C) ? (row_part[static_cast<size_t>(lane) * stride_p + 1] * sc0) : 0.0;
        double l1 = (lane + 32 < C) ? (row_part[static_cast<size_t>(lane + 32) * stride_p + 1] * sc1) : 0.0;
        double ltot = warp_reduce_sum(l0 + l1);
        if (lane == 0) sm_inv_l = (ltot > 0.0) ? (1.0 / ltot) : 0.0;
    }
    __syncthreads();

    const double inv_l = sm_inv_l;
    double e_part = 0.0;
    for (int d = tid; d < D; d += 128) {
        double sum = 0.0;
        for (int ch = 0; ch < C; ++ch) {
            sum = fma(row_part[static_cast<size_t>(ch) * stride_p + 2 + d], sm_sc[ch], sum);
        }
        const double v = sum * inv_l;
        e_part = fma(v, v, e_part);
    }
    e_part = warp_reduce_sum(e_part);
    if (lane == 0) sm_red[wid] = e_part;
    __syncthreads();
    if (wid == 0) {
        double e = warp_reduce_sum((lane < 4) ? sm_red[lane] : 0.0);
        if (lane == 0) {
            energy[row] = e;
            if (row_exact) row_exact[row] = 1;
            if (attn_stats) {
                if (!isfinite(e)) atomicAnd(&attn_stats->all_finite, 0);
                else atomicMaxDoublePos(&attn_stats->max_energy, e);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Device-Gated Exact-FP64 FlashAttention (for D <= 24, ZERO host sync!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ double lf_div_sqrtd(double v, double sroot, double rinv) {
    const double q0 = v * rinv;
    return fma(fma(-q0, sroot, v), rinv, q0);
}

template <int NK>
__device__ __forceinline__ double grp_sum(double v) {
    #pragma unroll
    for (int off = NK / 2; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

template <int NK>
__device__ __forceinline__ double grp_max(double v) {
    #pragma unroll
    for (int off = NK / 2; off >= 1; off >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__global__ void osoo_flash_prep_init_kernel(FlashPrep* pr) {
    pr->gmax = 0.0;
    pr->flag = 0;
}

__global__ void osoo_flash_knorm_kernel(
    const double* __restrict__ K, int N, int D, FlashPrep* __restrict__ pr, AttnStats* __restrict__ st) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarp = blockDim.x >> 5;
    const int gid = blockIdx.x * nwarp + wid;
    const int stride = gridDim.x * nwarp;
    double lmax = 0.0;
    double pabs = 0.0;
    int lfin = 1;
    for (int j = gid; j < N; j += stride) {
        const double* row = K + static_cast<size_t>(j) * D;
        double s = 0.0;
        for (int d = lane; d < D; d += 32) {
            double v = row[d];
            if (!isfinite(v)) lfin = 0;
            else pabs = fmax(pabs, fabs(v));
            s += v * v;
        }
        s = warp_reduce_sum(s);
        if (!isfinite(s)) lfin = 0;
        if (lane == 0) lmax = fmax(lmax, sqrt(s));
    }
    pabs = warp_reduce_max(pabs);
    if (!__all_sync(0xffffffffu, lfin)) {
        if (lane == 0) {
            atomicOr(&pr->flag, 2);
            if (st) { atomicAnd(&st->all_finite, 0); atomicExch(&st->need_engine2, 1); }
        }
        lmax = 0.0;
    }
    __shared__ double sm[32];
    __shared__ double smp[32];
    if (lane == 0) { sm[wid] = lmax; smp[wid] = pabs; }
    __syncthreads();
    if (wid == 0) {
        double v = warp_reduce_max((lane < nwarp) ? sm[lane] : 0.0);
        double vp = warp_reduce_max((lane < nwarp) ? smp[lane] : 0.0);
        if (lane == 0) {
            if (v > 0.0) atomicMaxDoublePos(&pr->gmax, v);
            if (st && vp > 0.0) atomicMaxDoublePos(&st->max_abs_p, vp);
        }
    }
}

__global__ void osoo_flash_rowshift_kernel(
    const double* __restrict__ Vq, int N, int D, double sroot,
    double* __restrict__ shift, FlashPrep* __restrict__ pr, AttnStats* __restrict__ st) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarp = blockDim.x >> 5;
    const int gid = blockIdx.x * nwarp + wid;
    const int stride = gridDim.x * nwarp;
    const double gmax = pr->gmax;
    const bool gok = ((pr->flag & 2) == 0) && isfinite(gmax);
    for (int i = gid; i < N; i += stride) {
        const double* row = Vq + static_cast<size_t>(i) * D;
        double s = 0.0;
        int lfin = 1;
        for (int d = lane; d < D; d += 32) {
            double v = row[d];
            if (!isfinite(v)) lfin = 0;
            s += v * v;
        }
        s = warp_reduce_sum(s);
        int ok = __all_sync(0xffffffffu, lfin && isfinite(s)) && gok;
        const double infl = 1.0 + (2.0 * static_cast<double>(D) + 8.0) * 1.1102230246251565e-16;
        double m = (sqrt(s) * gmax / sroot) * infl;
        m = __shfl_sync(0xffffffffu, m, 0);
        ok = __shfl_sync(0xffffffffu, ok, 0);
        if (!ok || !isfinite(m)) {
            if (lane == 0) {
                shift[i] = 0.0;
                atomicOr(&pr->flag, 2);
                if (st) { atomicAnd(&st->all_finite, 0); atomicExch(&st->need_engine2, 1); }
            }
            return;
        }
        if (!(2.0 * m <= 600.0)) {
            if (lane == 0) { shift[i] = 0.0; atomicOr(&pr->flag, 1); }
            continue;
        }
        if (lane == 0) shift[i] = m;
    }
}

template <int DMAX, int BM, int BN, int TRT, int TCT, int TRU, int TCU, int DSTATIC = 0>
__global__ void __launch_bounds__((BM / TRT) * (BN / TCT), (DMAX > 32 && BN > 32) ? 1 : 2)
osoo_flash_attn_auto_kernel(
    const double* __restrict__ Vq,
    const double* __restrict__ Kg,
    int N, int Drt, double sroot, double rinv,
    const double* __restrict__ shift,
    const FlashPrep* __restrict__ pr,
    double* __restrict__ energy,
    AttnStats* __restrict__ st) {
    const int fl = pr->flag;
    if (fl & 2) return;
    const bool online = (fl & 1) != 0;
    const int D = (DSTATIC > 0) ? DSTATIC : Drt;

    constexpr int TPB = (BM / TRT) * (BN / TCT);
    constexpr int NK = BN / TCT;
    constexpr int LDV = DMAX + 1;
    constexpr int LDK = DMAX + 1;
    constexpr int LDW = BN + 1;
    constexpr int NQD = DMAX / TCU;
    constexpr int NQG = BM / TRU;

    extern __shared__ double smem_f[];
    double* Vs = smem_f;
    double* Ks = Vs + BM * LDV;
    double* Ws = Ks + BN * LDK;
    double* lsm = Ws + BM * LDW;
    double* alf = lsm + BM;
    double* esm = alf + BM;

    const int tid = threadIdx.x;
    const int q0 = blockIdx.x * BM;
    const int ntile = (N + BN - 1) / BN;
    if (tid < BM) esm[tid] = 0.0;

    if (((D & 3) == 0) && (q0 + BM <= N)) {
        const int d4 = D >> 2;
        const int tot4 = BM * d4;
        const double4* Vq4 = reinterpret_cast<const double4*>(Vq + static_cast<size_t>(q0) * D);
        for (int idx = tid; idx < tot4; idx += TPB) {
            const int r = idx / d4;
            const int c4 = idx - r * d4;
            const double4 v = Vq4[idx];
            double* dst = Vs + r * LDV + (c4 << 2);
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        if (DMAX > D) {
            const int npad = (DMAX > D) ? (DMAX - D) : 1;
            for (int idx = tid; idx < BM * npad; idx += TPB) {
                const int r = idx / npad;
                const int c = idx - r * npad;
                Vs[r * LDV + D + c] = 0.0;
            }
        }
    } else {
        for (int idx = tid; idx < BM * DMAX; idx += TPB) {
            const int r = idx / DMAX;
            const int d = idx - r * DMAX;
            const int i = q0 + r;
            Vs[r * LDV + d] = (i < N && d < D) ? Vq[static_cast<size_t>(i) * D + d] : 0.0;
        }
    }
    if (DMAX > D) {
        const int npad = (DMAX > D) ? (DMAX - D) : 1;
        for (int idx = tid; idx < BN * npad; idx += TPB) {
            const int r = idx / npad;
            const int c = idx - r * npad;
            Ks[r * LDK + D + c] = 0.0;
        }
    }

    const int kg = tid % NK;
    const int qg = tid / NK;
    const int i0 = qg * TRT;
    double* wrow = Ws + i0 * LDW;
    const bool uact = tid < NQG * NQD;
    const int uqg = tid / NQD;
    const int uqd = tid % NQD;
    const int ui0 = uqg * TRU;

    double mshift[TRT], mo[TRT], lr[TRT];
    #pragma unroll
    for (int r = 0; r < TRT; ++r) {
        const int i = q0 + i0 + r;
        mshift[r] = (!online && i < N) ? shift[i] : 0.0;
        mo[r] = -INFINITY;
        lr[r] = 0.0;
    }
    double ou[TRU][TCU];
    #pragma unroll
    for (int a = 0; a < TRU; ++a)
        #pragma unroll
        for (int b = 0; b < TCU; ++b) ou[a][b] = 0.0;

    __syncthreads();

    for (int jt = 0; jt < ntile; ++jt) {
        const int jb = jt * BN;
        __syncthreads();
        if (((D & 3) == 0) && (jb + BN <= N)) {
            const int d4 = D >> 2;
            const int tot4 = BN * d4;
            const double4* Kg4 = reinterpret_cast<const double4*>(Kg + static_cast<size_t>(jb) * D);
            for (int idx = tid; idx < tot4; idx += TPB) {
                const int r = idx / d4;
                const int c4 = idx - r * d4;
                const double4 v = Kg4[idx];
                double* dst = Ks + r * LDK + (c4 << 2);
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
            }
        } else {
            for (int idx = tid; idx < BN * DMAX; idx += TPB) {
                const int r = idx / DMAX;
                const int d = idx - r * DMAX;
                const int j = jb + r;
                Ks[r * LDK + d] = (j < N && d < D) ? Kg[static_cast<size_t>(j) * D + d] : 0.0;
            }
        }
        __syncthreads();

        double acc[TRT][TCT];
        #pragma unroll
        for (int a = 0; a < TRT; ++a)
            #pragma unroll
            for (int b = 0; b < TCT; ++b) acc[a][b] = 0.0;

        const double* vptr = Vs + i0 * LDV;
        const double* kptr = Ks + kg * LDK;
        #pragma unroll 16
        for (int d = 0; d < D; ++d) {
            double vv[TRT], pp[TCT];
            #pragma unroll
            for (int a = 0; a < TRT; ++a) vv[a] = vptr[a * LDV + d];
            #pragma unroll
            for (int b = 0; b < TCT; ++b) pp[b] = kptr[b * NK * LDK + d];
            #pragma unroll
            for (int a = 0; a < TRT; ++a)
                #pragma unroll
                for (int b = 0; b < TCT; ++b) acc[a][b] = fma(vv[a], pp[b], acc[a][b]);
        }

        bool jok[TCT];
        #pragma unroll
        for (int b = 0; b < TCT; ++b) jok[b] = (jb + kg + b * NK) < N;
        #pragma unroll
        for (int a = 0; a < TRT; ++a)
            #pragma unroll
            for (int b = 0; b < TCT; ++b)
                acc[a][b] = jok[b] ? lf_div_sqrtd(acc[a][b], sroot, rinv) : -INFINITY;

        double mrow[TRT];
        if (online) {
            #pragma unroll
            for (int a = 0; a < TRT; ++a) {
                double m = -INFINITY;
                #pragma unroll
                for (int b = 0; b < TCT; ++b) m = fmax(m, acc[a][b]);
                m = grp_max<NK>(m);
                double newm = fmax(mo[a], m);
                double al = (m == -INFINITY) ? 1.0 :
                            ((mo[a] == -INFINITY) ? 0.0 :
                            ((newm == mo[a]) ? 1.0 : exp(mo[a] - newm)));
                if (m != -INFINITY) mo[a] = newm;
                mrow[a] = mo[a];
                lr[a] *= al;
                if (kg == 0) alf[i0 + a] = al;
            }
        } else {
            #pragma unroll
            for (int a = 0; a < TRT; ++a) mrow[a] = mshift[a];
        }

        #pragma unroll
        for (int a = 0; a < TRT; ++a) {
            const bool aok = mrow[a] > -INFINITY;
            double tsum = 0.0;
            #pragma unroll
            for (int b = 0; b < TCT; ++b) {
                double w = (aok && jok[b]) ? exp(acc[a][b] - mrow[a]) : 0.0;
                wrow[a * LDW + kg + b * NK] = w;
                tsum += w;
            }
            lr[a] += tsum;
        }
        __syncthreads();

        if (uact) {
            if (online) {
                #pragma unroll
                for (int a = 0; a < TRU; ++a) {
                    const double al = alf[ui0 + a];
                    #pragma unroll
                    for (int b = 0; b < TCU; ++b) ou[a][b] *= al;
                }
            }
            const double* uw = Ws + ui0 * LDW;
            const double* uk = Ks + uqd;
            #pragma unroll 16
            for (int j = 0; j < BN; ++j) {
                double wv[TRU], pv[TCU];
                #pragma unroll
                for (int a = 0; a < TRU; ++a) wv[a] = uw[a * LDW + j];
                #pragma unroll
                for (int b = 0; b < TCU; ++b) pv[b] = uk[j * LDK + b * NQD];
                #pragma unroll
                for (int a = 0; a < TRU; ++a)
                    #pragma unroll
                    for (int b = 0; b < TCU; ++b) ou[a][b] = fma(wv[a], pv[b], ou[a][b]);
            }
        }
    }

    #pragma unroll
    for (int a = 0; a < TRT; ++a) {
        const double s = grp_sum<NK>(lr[a]);
        if (kg == 0) lsm[i0 + a] = s;
    }
    __syncthreads();

    if (uact) {
        #pragma unroll
        for (int a = 0; a < TRU; ++a) {
            const double ls = lsm[ui0 + a];
            double e = 0.0;
            if (ls > 0.0 && isfinite(ls)) {
                #pragma unroll
                for (int b = 0; b < TCU; ++b) {
                    const double v = ou[a][b] / ls;
                    e = fma(v, v, e);
                }
            }
            atomicAdd(&esm[ui0 + a], e);
        }
    }
    __syncthreads();
    if (tid < BM && q0 + tid < N) {
        const double e = esm[tid];
        energy[q0 + tid] = e;
        if (st) {
            if (!isfinite(e)) atomicAnd(&st->all_finite, 0);
            else atomicMaxDoublePos(&st->max_energy, e);
        }
    }
}

// -----------------------------------------------------------------------------
// Engine 2: Exact FP64 Strip Kernels & Host-Batched Flag Recompute Kernels
// -----------------------------------------------------------------------------
__global__ void osoo_row_softmax_f64_kernel(double* __restrict__ S, int rows, int N) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    double* row = S + static_cast<size_t>(r) * N;
    double lmax = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) lmax = fmax(lmax, row[j]);
    lmax = warp_reduce_max(lmax);
    __shared__ double smem[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane == 0) smem[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        double v = warp_reduce_max((lane < nwarps) ? smem[lane] : -INFINITY);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    const double rmax = smem[0];

    double lsum = 0.0;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        double e = exp(row[j] - rmax);
        row[j] = e;
        lsum += e;
    }
    lsum = warp_reduce_sum(lsum);
    if (lane == 0) smem[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        double v = warp_reduce_sum((lane < nwarps) ? smem[lane] : 0.0);
        if (lane == 0) smem[0] = (v > 0.0) ? (1.0 / v) : 0.0;
    }
    __syncthreads();
    const double inv = smem[0];
    for (int j = threadIdx.x; j < N; j += blockDim.x) row[j] *= inv;
}

__global__ void osoo_row_sum_sq_f64_kernel(
    const double* __restrict__ U,
    double* __restrict__ energy,
    AttnStats* __restrict__ st,
    int rows, int D) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const double* row = U + static_cast<size_t>(r) * D;
    double acc = 0.0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        double v = row[d];
        acc = fma(v, v, acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ double smem[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        double v = warp_reduce_sum((lane < nwarps) ? smem[lane] : 0.0);
        if (lane == 0) {
            energy[r] = v;
            if (st) {
                if (!isfinite(v)) atomicAnd(&st->all_finite, 0);
                else atomicMaxDoublePos(&st->max_energy, v);
            }
        }
    }
}

__global__ void osoo_scan_p_stats_kernel(
    const double* __restrict__ P, size_t p_elems, AttnStats* __restrict__ st) {
    double lmax = 0.0;
    int lfin = 1;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         i < p_elems;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        double v = P[i];
        if (!isfinite(v)) lfin = 0;
        else lmax = fmax(lmax, fabs(v));
    }
    lmax = warp_reduce_max(lmax);
    lfin = __all_sync(0xffffffffu, lfin);
    __shared__ double sm[32];
    __shared__ int smf[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane == 0) { sm[wid] = lmax; smf[wid] = lfin; }
    __syncthreads();
    if (wid == 0) {
        double vp = warp_reduce_max((lane < nwarps) ? sm[lane] : 0.0);
        int vf = __all_sync(0xffffffffu, (lane < nwarps) ? smf[lane] : 1);
        if (lane == 0) {
            if (vp > 0.0) atomicMaxDoublePos(&st->max_abs_p, vp);
            if (!vf) atomicAnd(&st->all_finite, 0);
        }
    }
}

__global__ void osoo_gather_flag_q_kernel(
    const double* __restrict__ Q,
    const int* __restrict__ flag_idx,
    int b0, int bc, int D,
    double* __restrict__ Qout) {
    const int total = bc * D;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int i = idx / D;
        const int d = idx - i * D;
        Qout[idx] = Q[static_cast<size_t>(flag_idx[b0 + i]) * D + d];
    }
}

__global__ void osoo_flag_energy_kernel(
    const double* __restrict__ U,
    const int* __restrict__ flag_idx,
    int b0, int bc, int D,
    double* __restrict__ energy,
    uint8_t* __restrict__ row_exact,
    AttnStats* __restrict__ st) {
    const int i = blockIdx.x;
    if (i >= bc) return;
    const double* u = U + static_cast<size_t>(i) * D;
    double e = 0.0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        double v = u[d];
        e = fma(v, v, e);
    }
    e = warp_reduce_sum(e);
    __shared__ double smem[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane == 0) smem[wid] = e;
    __syncthreads();
    if (wid == 0) {
        double v = warp_reduce_sum((lane < nwarps) ? smem[lane] : 0.0);
        if (lane == 0) {
            const int row = flag_idx[b0 + i];
            energy[row] = v;
            if (row_exact) row_exact[row] = 1;
            if (st) {
                if (!isfinite(v)) atomicAnd(&st->all_finite, 0);
                else atomicMaxDoublePos(&st->max_energy, v);
            }
        }
    }
}

__global__ void osoo_fill_const_f64_kernel(double* dst, int N, double val) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        dst[i] = val;
    }
}

}  // namespace osoo
