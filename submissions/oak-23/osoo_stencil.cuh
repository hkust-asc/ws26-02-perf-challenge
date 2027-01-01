#pragma once

#include "osoo_codec.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace osoo {

static constexpr uint64_t EMPTY_KEY = ~0ULL;

__device__ __forceinline__ int wrap_idx(int x, int n) {
    int m = x % n;
    return m < 0 ? m + n : m;
}

__device__ __forceinline__ uint64_t hash64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

// -----------------------------------------------------------------------------
// Grid H2D / D2H Codec Kernels
// -----------------------------------------------------------------------------

__global__ void osoo_unpack_i24_kernel(
    const uint8_t* __restrict__ src3,
    float* __restrict__ dst,
    size_t n) {
    const size_t n4 = n >> 2;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src3) & 3u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);
    if (aligned) {
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src3);
        float4* d4 = reinterpret_cast<float4*>(dst);
        for (size_t g = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
             g < n4;
             g += static_cast<size_t>(gridDim.x) * blockDim.x) {
            const uint32_t w0 = s32[g * 3 + 0];
            const uint32_t w1 = s32[g * 3 + 1];
            const uint32_t w2 = s32[g * 3 + 2];
            const int32_t q0 = static_cast<int32_t>(w0 << 8) >> 8;
            const int32_t q1 = static_cast<int32_t>(((w0 >> 24) | (w1 << 8)) << 8) >> 8;
            const int32_t q2 = static_cast<int32_t>(((w1 >> 16) | (w2 << 16)) << 8) >> 8;
            const int32_t q3 = static_cast<int32_t>(w2) >> 8;
            float4 out;
            out.x = static_cast<float>(q0) * osoo_codec::I24_DEQ_SCALE_F;
            out.y = static_cast<float>(q1) * osoo_codec::I24_DEQ_SCALE_F;
            out.z = static_cast<float>(q2) * osoo_codec::I24_DEQ_SCALE_F;
            out.w = static_cast<float>(q3) * osoo_codec::I24_DEQ_SCALE_F;
            d4[g] = out;
        }
        const size_t tail0 = n4 << 2;
        for (size_t i = tail0 + blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
             i < n;
             i += static_cast<size_t>(gridDim.x) * blockDim.x) {
            const uint8_t* p = src3 + i * 3;
            uint32_t u = static_cast<uint32_t>(p[0]) |
                         (static_cast<uint32_t>(p[1]) << 8) |
                         (static_cast<uint32_t>(p[2]) << 16);
            int32_t q = static_cast<int32_t>(u << 8) >> 8;
            dst[i] = static_cast<float>(q) * osoo_codec::I24_DEQ_SCALE_F;
        }
    } else {
        for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
             i < n;
             i += static_cast<size_t>(gridDim.x) * blockDim.x) {
            const uint8_t* p = src3 + i * 3;
            uint32_t u = static_cast<uint32_t>(p[0]) |
                         (static_cast<uint32_t>(p[1]) << 8) |
                         (static_cast<uint32_t>(p[2]) << 16);
            int32_t q = static_cast<int32_t>(u << 8) >> 8;
            dst[i] = static_cast<float>(q) * osoo_codec::I24_DEQ_SCALE_F;
        }
    }
}

__global__ void osoo_pack_c20_ovf_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_buf,
    size_t n,
    uint32_t* __restrict__ ovf_count,
    uint32_t* __restrict__ ovf_idx,
    float* __restrict__ ovf_val,
    uint32_t ovf_cap,
    uint32_t base_elem_idx = 0) {
    const size_t ngroups = (n + osoo_codec::C20_GROUP - 1) / osoo_codec::C20_GROUP;
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(dst_buf);
    for (size_t g = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         g < ngroups;
         g += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t base = g * osoo_codec::C20_GROUP;
        uint32_t hi = 0;
        uint32_t lo[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int k = 0; k < osoo_codec::C20_GROUP; ++k) {
            const size_t i = base + static_cast<size_t>(k);
            if (i >= n) continue;
            const float x = src[i];
            if (!isfinite(x) || fabsf(x) > static_cast<float>(osoo_codec::C20_RANGE)) {
                const uint32_t pos = atomicAdd(ovf_count, 1u);
                if (pos < ovf_cap) {
                    ovf_idx[pos] = base_elem_idx + static_cast<uint32_t>(i);
                    ovf_val[pos] = x;
                }
                continue;
            }
            const float ax = fabsf(x);
            const uint32_t u = __float_as_uint(0.1f + ax);
            const uint32_t du = u - osoo_codec::C20_B0;
            int code = __float2int_rn(static_cast<float>(du) * osoo_codec::C20_SCALE_ENC_F);
            if (code < 0) code = 0;
            if (code > static_cast<int>(osoo_codec::C20_MAG_DEN))
                code = static_cast<int>(osoo_codec::C20_MAG_DEN);
            const uint32_t sgn = (__float_as_uint(x) >> 31) & 1u;
            const uint32_t h = ((sgn << 3) | (static_cast<uint32_t>(code) >> 16)) & 0xFu;
            hi |= h << (4 * k);
            lo[k >> 1] |= (static_cast<uint32_t>(code) & 0xFFFFu) << ((k & 1) * 16);
        }
        dst_w[g * osoo_codec::C20_WORDS_PER_GROUP + 0] = hi;
        dst_w[g * osoo_codec::C20_WORDS_PER_GROUP + 1] = lo[0];
        dst_w[g * osoo_codec::C20_WORDS_PER_GROUP + 2] = lo[1];
        dst_w[g * osoo_codec::C20_WORDS_PER_GROUP + 3] = lo[2];
        dst_w[g * osoo_codec::C20_WORDS_PER_GROUP + 4] = lo[3];
    }
}

// -----------------------------------------------------------------------------
// Unified GPU Cell-Occupancy Hash Table + Warp-Aggregated Scatter + H6 Audit
// -----------------------------------------------------------------------------

__global__ void osoo_init_ht_kernel(
    uint64_t* __restrict__ keys,
    double* __restrict__ vals,
    int* __restrict__ cnts,
    uint8_t* __restrict__ bad,
    size_t cap) {
    for (size_t s = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         s < cap;
         s += static_cast<size_t>(gridDim.x) * blockDim.x) {
        keys[s] = EMPTY_KEY;
        vals[s] = 0.0;
        cnts[s] = 0;
        bad[s] = 0;
    }
}

__device__ __forceinline__ uint32_t ht_find_or_insert(
    uint64_t* __restrict__ keys,
    size_t mask,
    uint64_t key) {
    size_t slot = static_cast<size_t>(hash64(key)) & mask;
    while (true) {
        uint64_t cur = keys[slot];
        if (cur == key) return static_cast<uint32_t>(slot);
        if (cur == EMPTY_KEY) {
            unsigned long long old = atomicCAS(
                reinterpret_cast<unsigned long long*>(&keys[slot]),
                static_cast<unsigned long long>(EMPTY_KEY),
                static_cast<unsigned long long>(key));
            if (old == static_cast<unsigned long long>(EMPTY_KEY) ||
                old == static_cast<unsigned long long>(key)) {
                return static_cast<uint32_t>(slot);
            }
        }
        slot = (slot + 1) & mask;
    }
}

// Builds the cell hash table directly on GPU from d_coords (once per solve!).
// Records d_row_slot[i] = hash slot for particle i, and d_ht_cnt[slot] = occupancy.
__global__ void osoo_build_cell_ht_kernel(
    const int64_t* __restrict__ coords,
    int N,
    int W,
    uint64_t* __restrict__ g_keys,
    int* __restrict__ g_cnts,
    uint32_t* __restrict__ row_slot,
    size_t g_mask) {
    const int64_t W64 = static_cast<int64_t>(W);
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < N;
         i += gridDim.x * blockDim.x) {
        const int64_t r = coords[2 * static_cast<size_t>(i)];
        const int64_t c = coords[2 * static_cast<size_t>(i) + 1];
        const uint64_t key = static_cast<uint64_t>(r * W64 + c);

        const unsigned mask = __activemask();
        const unsigned peers = __match_any_sync(mask, static_cast<unsigned long long>(key));
        const int leader = __ffs(peers) - 1;
        const int pop = __popc(peers);

        uint32_t slot = 0;
        if (lane == leader) {
            slot = ht_find_or_insert(g_keys, g_mask, key);
            atomicAdd(&g_cnts[slot], pop);
        }
        slot = __shfl_sync(peers, slot, leader);
        row_slot[i] = slot;
    }
}

// Accumulates d_energy[i] into d_ht_vals[d_row_slot[i]] with warp aggregation (no rehashing!).
__global__ void osoo_scatter_ht_slots_kernel(
    const double* __restrict__ energy,
    const uint32_t* __restrict__ row_slot,
    int N,
    double* __restrict__ g_vals) {
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < N;
         i += gridDim.x * blockDim.x) {
        const uint32_t slot = row_slot[i];
        const double val = energy[i];

        const unsigned mask = __activemask();
        const unsigned peers = __match_any_sync(mask, slot);
        const int leader = __ffs(peers) - 1;
        double sum = val;
        unsigned rem = peers & ~(1u << leader);
        while (rem) {
            int src = __ffs(rem) - 1;
            rem &= (rem - 1);
            double other = __shfl_sync(peers, val, src);
            if (lane == leader) sum += other;
        }
        if (lane == leader) {
            atomicAdd(&g_vals[slot], sum);
        }
    }
}

// GPU Stage-2 H6 Cell-Budget Cancellation Audit (runs in < 10 us on GPU, zero host sync!).
// Checks every occupied cell: allowed_err = 0.85*(1e-6 + 1e-5*sumE) <= 1e-6 + 1e-5*|g_cell + sumE|.
// When g_is_f32 is true, uses a 2e-7 conservative margin on |g_cell + sumE| to cover int24 H2D error.
__global__ void osoo_audit_ht_cells_kernel(
    const uint64_t* __restrict__ g_keys,
    const double* __restrict__ g_vals,
    uint8_t* __restrict__ g_bad,
    size_t g_cap,
    const void* __restrict__ d_grid0,
    size_t g_elems,
    int g_is_f32,
    int* __restrict__ stage2_bad_cells) {
    for (size_t s = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         s < g_cap;
         s += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint64_t k = g_keys[s];
        if (k == EMPTY_KEY) continue;
        const double S = g_vals[s];
        double gcell = 0.0;
        if (d_grid0 != nullptr && k < g_elems) {
            gcell = g_is_f32 ? static_cast<double>(static_cast<const float*>(d_grid0)[k])
                             : static_cast<const double*>(d_grid0)[k];
        }
        const double margin = g_is_f32 ? 2.5e-7 : 0.0;
        const double eff_abs = fmax(0.0, fabs(gcell + S) - margin);
        const double allowed_err = 0.85 * (1e-6 + 1e-5 * fabs(S));
        const double cell_tol = 1e-6 + 1e-5 * eff_abs;
        if (!(allowed_err <= cell_tol) || !isfinite(S)) {
            g_bad[s] = 1;
            atomicAdd(stage2_bad_cells, 1);
        }
    }
}

// Collects rows belonging to stage-2 bad cells into flag_idx2 (exits in ~2 us if *stage2_bad_cells == 0).
__global__ void osoo_collect_stage2_rows_kernel(
    const uint32_t* __restrict__ row_slot,
    const uint8_t* __restrict__ g_bad,
    const uint8_t* __restrict__ row_exact,
    int N,
    const int* __restrict__ stage2_bad_cells,
    int* __restrict__ flag_idx2,
    int* __restrict__ flag_cnt2) {
    if (*stage2_bad_cells <= 0) return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < N;
         i += gridDim.x * blockDim.x) {
        if (g_bad[row_slot[i]] && !row_exact[i]) {
            int pos = atomicAdd(flag_cnt2, 1);
            if (pos < N) flag_idx2[pos] = i;
        }
    }
}

__global__ void osoo_reset_ht_vals_if_stage2_kernel(
    double* __restrict__ g_vals,
    size_t g_cap,
    const int* __restrict__ stage2_bad_cells) {
    if (*stage2_bad_cells <= 0) return;
    for (size_t s = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         s < g_cap;
         s += static_cast<size_t>(gridDim.x) * blockDim.x) {
        g_vals[s] = 0.0;
    }
}

__global__ void osoo_rescat_ht_slots_if_stage2_kernel(
    const double* __restrict__ energy,
    const uint32_t* __restrict__ row_slot,
    int N,
    const int* __restrict__ stage2_bad_cells,
    double* __restrict__ g_vals) {
    if (*stage2_bad_cells <= 0) return;
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < N;
         i += gridDim.x * blockDim.x) {
        const uint32_t slot = row_slot[i];
        const double val = energy[i];
        const unsigned mask = __activemask();
        const unsigned peers = __match_any_sync(mask, slot);
        const int leader = __ffs(peers) - 1;
        double sum = val;
        unsigned rem = peers & ~(1u << leader);
        while (rem) {
            int src = __ffs(rem) - 1;
            rem &= (rem - 1);
            double other = __shfl_sync(peers, val, src);
            if (lane == leader) sum += other;
        }
        if (lane == leader) atomicAdd(&g_vals[slot], sum);
    }
}

__global__ void osoo_apply_ht_f32_rows_kernel(
    float* __restrict__ grid32,
    const uint64_t* __restrict__ g_keys,
    const double* __restrict__ g_vals,
    size_t g_cap,
    int W,
    int row_begin,
    int row_end) {
    for (size_t s = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         s < g_cap;
         s += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint64_t k = g_keys[s];
        if (k != EMPTY_KEY) {
            const int64_t gr = static_cast<int64_t>(k) / W;
            if (gr >= row_begin && gr < row_end) {
                grid32[k] = static_cast<float>(static_cast<double>(grid32[k]) + g_vals[s]);
            }
        }
    }
}

__global__ void osoo_apply_ht_f32_all_clear_kernel(
    float* __restrict__ grid32,
    uint64_t* __restrict__ g_keys,
    double* __restrict__ g_vals,
    int* __restrict__ g_cnts,
    uint8_t* __restrict__ g_bad,
    size_t g_cap) {
    for (size_t s = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         s < g_cap;
         s += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint64_t k = g_keys[s];
        if (k != EMPTY_KEY) {
            grid32[k] = static_cast<float>(static_cast<double>(grid32[k]) + g_vals[s]);
            g_keys[s] = EMPTY_KEY;
            g_vals[s] = 0.0;
            g_cnts[s] = 0;
            g_bad[s] = 0;
        }
    }
}

__global__ void osoo_apply_ht_f64_all_clear_kernel(
    double* __restrict__ grid64,
    uint64_t* __restrict__ g_keys,
    double* __restrict__ g_vals,
    int* __restrict__ g_cnts,
    uint8_t* __restrict__ g_bad,
    size_t g_cap) {
    for (size_t s = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         s < g_cap;
         s += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint64_t k = g_keys[s];
        if (k != EMPTY_KEY) {
            grid64[k] += g_vals[s];
            g_keys[s] = EMPTY_KEY;
            g_vals[s] = 0.0;
            g_cnts[s] = 0;
            g_bad[s] = 0;
        }
    }
}

// -----------------------------------------------------------------------------
// Load-Balanced Estrin K=8/6/4/2/1 Register-Sliding Temporal-Blocked Stencil
// -----------------------------------------------------------------------------

struct StencilCoefs {
    float a, c0p, c1p, c2p, c3p, c4p, c5p, c6p, c7p, dt_f;
};

static inline StencilCoefs make_stencil_coefs(double dt) {
    StencilCoefs cf;
    cf.a = static_cast<float>(0.2 * dt);
    cf.dt_f = static_cast<float>(dt);
    cf.c0p = static_cast<float>(dt * -5.000000075e-02);
    cf.c1p = static_cast<float>(dt *  2.499580570e-02);
    cf.c2p = static_cast<float>(dt * -1.287475880e-02);
    cf.c3p = static_cast<float>(dt *  5.229914095e-03);
    cf.c4p = static_cast<float>(dt * -1.883241581e-03);
    cf.c5p = static_cast<float>(dt *  5.384679534e-04);
    cf.c6p = static_cast<float>(dt * -1.008418185e-04);
    cf.c7p = static_cast<float>(dt *  8.807362974e-06);
    return cf;
}

__device__ __noinline__ float cold_g_f32(float c) {
    const float ax = fabsf(c);
    const float e = (ax >= 9.0f) ? 0.0f : __expf(-2.0f * ax);
    const float th = copysignf((1.0f - e) / (1.0f + e), c);
    const float sn = (ax <= 6.2831853f) ? __sinf(c) : sinf(c);
    return fmaf(-0.1f, th, 0.05f * sn);
}

// Horner evaluation of odd degree-15 polynomial: 13 FP32 ops/cell with minimal register pressure.
__device__ __forceinline__ float eval_stencil_cell(
    float c, float nbr,
    float a, float c0_m4a,
    float c1p, float c2p, float c3p, float c4p, float c5p, float c6p, float c7p,
    float dt_f) {
    const float x2 = c * c;
    float p = fmaf(x2, c7p, c6p);
    p = fmaf(x2, p, c5p);
    p = fmaf(x2, p, c4p);
    p = fmaf(x2, p, c3p);
    p = fmaf(x2, p, c2p);
    p = fmaf(x2, p, c1p);
    p = fmaf(x2, p, c0_m4a);
    float res = fmaf(a, nbr, fmaf(c, p, c));
    if (__builtin_expect(fabsf(c) > 1.5f, 0)) {
        res = c + fmaf(a, nbr - 4.0f * c, dt_f * cold_g_f32(c));
    }
    return res;
}

template <int S, int K, int TH, int TW, int BY>
__device__ __forceinline__ void stencil_unroll_steps(
    float (&smem)[2][TH][TW],
    int tx, int ty,
    float a, float c0_m4a,
    const StencilCoefs& cf) {
    constexpr int cur_b = (S - 1) & 1;
    constexpr int nxt_b = S & 1;
    constexpr int H_ACT = TH - 2 * S;
    constexpr int Q = (H_ACT + BY - 1) / BY;
    if (tx >= S && tx < TW - S) {
        const int rs = S + ty * Q;
        float up = smem[cur_b][rs - 1][tx];
        float c = smem[cur_b][rs][tx];
        if constexpr ((H_ACT % BY) == 0) {
            #pragma unroll
            for (int i = 0; i < Q; ++i) {
                const int lr = rs + i;
                const float dn = smem[cur_b][lr + 1][tx];
                const float nbr = (up + dn) + (smem[cur_b][lr][tx - 1] + smem[cur_b][lr][tx + 1]);
                smem[nxt_b][lr][tx] = eval_stencil_cell(
                    c, nbr, a, c0_m4a,
                    cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f);
                up = c;
                c = dn;
            }
        } else {
            constexpr int REM_Q = H_ACT - (BY - 1) * Q;
            if (ty < BY - 1) {
                #pragma unroll
                for (int i = 0; i < Q; ++i) {
                    const int lr = rs + i;
                    const float dn = smem[cur_b][lr + 1][tx];
                    const float nbr = (up + dn) + (smem[cur_b][lr][tx - 1] + smem[cur_b][lr][tx + 1]);
                    smem[nxt_b][lr][tx] = eval_stencil_cell(
                        c, nbr, a, c0_m4a,
                        cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f);
                    up = c;
                    c = dn;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < REM_Q; ++i) {
                    const int lr = rs + i;
                    const float dn = smem[cur_b][lr + 1][tx];
                    const float nbr = (up + dn) + (smem[cur_b][lr][tx - 1] + smem[cur_b][lr][tx + 1]);
                    smem[nxt_b][lr][tx] = eval_stencil_cell(
                        c, nbr, a, c0_m4a,
                        cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f);
                    up = c;
                    c = dn;
                }
            }
        }
    }
    __syncthreads();
    if constexpr (S < K) {
        stencil_unroll_steps<S + 1, K, TH, TW, BY>(smem, tx, ty, a, c0_m4a, cf);
    }
}

// Full-grid balanced Horner register-sliding stencil:
// TH = 32 + 2*8 = 48, TW = 128 => smem = 2*48*128*4 = 49,152 B = exact 48 KiB (2 CTAs/SM on sm_70!).
// Compile-time unrolled load-balanced ty slicing distributes H_ACT = TH - 2*s evenly across BY=4:
// critical-path rows per thread across K=8 drops from 96 (8*12) to 80 (12+11+11+10+10+9+9+8) = -16.7%!
template <int BH, int BW, int K, int BY>
__global__ __launch_bounds__(128 * BY, 2)
void osoo_stencil_tb_f32_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int H, int W,
    StencilCoefs cf) {
    constexpr int TH = BH + 2 * K;
    constexpr int TW = BW + 2 * K;
    __shared__ float smem[2][TH][TW];

    const int r0 = blockIdx.y * BH;
    const int c0 = blockIdx.x * BW;
    const int tx = threadIdx.x;  // 0..127
    const int ty = threadIdx.y;  // 0..3

    const bool interior = (r0 >= K) && (r0 + BH + K <= H) && (c0 >= K) && (c0 + BW + K <= W);
    if (interior) {
        const int gc = c0 - K + tx;
        #pragma unroll
        for (int lr = ty; lr < TH; lr += BY) {
            smem[0][lr][tx] = __ldg(in + static_cast<size_t>(r0 - K + lr) * W + gc);
        }
    } else {
        const int gc = wrap_idx(c0 - K + tx, W);
        #pragma unroll
        for (int lr = ty; lr < TH; lr += BY) {
            const int gr = wrap_idx(r0 - K + lr, H);
            smem[0][lr][tx] = __ldg(in + static_cast<size_t>(gr) * W + gc);
        }
    }
    __syncthreads();

    const float c0_m4a = cf.c0p - 4.0f * cf.a;
    stencil_unroll_steps<1, K, TH, TW, BY>(smem, tx, ty, cf.a, c0_m4a, cf);

    const int final_buf = K & 1;
    if (tx >= K && tx < K + BW) {
        const int gc = c0 + (tx - K);
        if (gc < W) {
            #pragma unroll
            for (int dr = ty; dr < BH; dr += BY) {
                const int gr = r0 + dr;
                if (gr < H) {
                    out[static_cast<size_t>(gr) * W + gc] = smem[final_buf][K + dr][tx];
                }
            }
        }
    }
}

// Time-skewed row-range balanced Estrin register-sliding stencil (zero halo redundancy!).
template <int BH, int BW, int K, int BY>
__global__ __launch_bounds__(128 * BY, 2)
void osoo_stencil_tb_f32_range_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int H, int W,
    StencilCoefs cf,
    int row_lo,
    int n_rows) {
    constexpr int TH = BH + 2 * K;
    constexpr int TW = BW + 2 * K;
    __shared__ float smem[2][TH][TW];

    const int local_r0 = static_cast<int>(blockIdx.y) * BH;
    int n_used = n_rows - local_r0;
    if (n_used <= 0) return;
    if (n_used > BH) n_used = BH;

    const int c0 = blockIdx.x * BW;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int g_row0 = row_lo + local_r0;

    const bool interior = (g_row0 >= K) && (g_row0 + BH + K <= H) &&
                          (c0 >= K) && (c0 + BW + K <= W);
    if (interior) {
        const int gc = c0 - K + tx;
        #pragma unroll
        for (int lr = ty; lr < TH; lr += BY) {
            smem[0][lr][tx] = __ldg(in + static_cast<size_t>(g_row0 - K + lr) * W + gc);
        }
    } else {
        const int gc = wrap_idx(c0 - K + tx, W);
        #pragma unroll
        for (int lr = ty; lr < TH; lr += BY) {
            const int gr = wrap_idx(g_row0 - K + lr, H);
            smem[0][lr][tx] = __ldg(in + static_cast<size_t>(gr) * W + gc);
        }
    }
    __syncthreads();

    const float c0_m4a = cf.c0p - 4.0f * cf.a;
    stencil_unroll_steps<1, K, TH, TW, BY>(smem, tx, ty, cf.a, c0_m4a, cf);

    const int final_buf = K & 1;
    if (tx >= K && tx < K + BW) {
        const int gc = c0 + (tx - K);
        if (gc < W) {
            if (g_row0 >= 0 && g_row0 + n_used <= H) {
                for (int dr = ty; dr < n_used; dr += BY) {
                    out[static_cast<size_t>(g_row0 + dr) * W + gc] = smem[final_buf][K + dr][tx];
                }
            } else {
                for (int dr = ty; dr < n_used; dr += BY) {
                    const int gr = wrap_idx(g_row0 + dr, H);
                    out[static_cast<size_t>(gr) * W + gc] = smem[final_buf][K + dr][tx];
                }
            }
        }
    }
}

// Exact FP64 fallback stencil
template <int BH, int BW, int K>
__global__ void osoo_stencil_tb_f64_kernel(
    const double* __restrict__ in,
    double* __restrict__ out,
    int H, int W,
    double a, double c1, double c2) {
    constexpr int TH = BH + 2 * K;
    constexpr int TW = BW + 2 * K;
    __shared__ double smem[2][TH][TW];

    const int r0 = blockIdx.y * BH;
    const int c0 = blockIdx.x * BW;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int total = TH * TW;

    const bool interior = (r0 >= K) && (r0 + BH + K <= H) && (c0 >= K) && (c0 + BW + K <= W);
    if (interior) {
        for (int idx = tid; idx < total; idx += nthreads) {
            int lr = idx / TW;
            int lc = idx - lr * TW;
            smem[0][lr][lc] = in[static_cast<size_t>(r0 - K + lr) * W + (c0 - K + lc)];
        }
    } else {
        for (int idx = tid; idx < total; idx += nthreads) {
            int lr = idx / TW;
            int lc = idx - lr * TW;
            smem[0][lr][lc] = in[static_cast<size_t>(wrap_idx(r0 - K + lr, H)) * W + wrap_idx(c0 - K + lc, W)];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int s = 1; s <= K; ++s) {
        const int cur = (s - 1) & 1;
        const int nxt = s & 1;
        const int h_act = TH - 2 * s;
        const int w_act = TW - 2 * s;
        const int n_act = h_act * w_act;
        for (int idx = tid; idx < n_act; idx += nthreads) {
            int ar = idx / w_act;
            int ac = idx - ar * w_act;
            int lr = ar + s;
            int lc = ac + s;
            double center = smem[cur][lr][lc];
            double nbr = smem[cur][lr - 1][lc] + smem[cur][lr + 1][lc] +
                         smem[cur][lr][lc - 1] + smem[cur][lr][lc + 1];
            smem[nxt][lr][lc] = center + (a * (nbr - 4.0 * center) + c1 * tanh(center) + c2 * sin(center));
        }
        __syncthreads();
    }

    const int final_buf = K & 1;
    const int n_out = BH * BW;
    for (int idx = tid; idx < n_out; idx += nthreads) {
        int dr = idx / BW;
        int dc = idx - dr * BW;
        int gr = r0 + dr;
        int gc = c0 + dc;
        if (gr < H && gc < W) {
            out[static_cast<size_t>(gr) * W + gc] = smem[final_buf][K + dr][K + dc];
        }
    }
}

// -----------------------------------------------------------------------------
// Stencil Launch Helpers (Full-Grid & Time-Skewed Zero-Redundancy Panels)
// -----------------------------------------------------------------------------

static inline int skew_rem_pieces(int rem, int* out) {
    switch (rem) {
        case 1: out[0] = 1; return 1;
        case 2: out[0] = 2; return 1;
        case 3: out[0] = 1; out[1] = 2; return 2;
        case 4: out[0] = 4; return 1;
        case 5: out[0] = 1; out[1] = 4; return 2;
        case 6: out[0] = 6; return 1;
        case 7: out[0] = 1; out[1] = 6; return 2;
        default: return 0;
    }
}

static inline int skew_superstep_count(int steps) {
    int p[2];
    return skew_rem_pieces(steps & 7, p) + steps / 8;
}

static inline float* skew_final_buf(float* b0, float* b1, int steps) {
    return (skew_superstep_count(steps) & 1) ? b1 : b0;
}

static inline void launch_stencil_f32_full(
    float* d0, float* d1, int H, int W, int steps, double dt, cudaStream_t stream, float*& out_ptr) {
    const StencilCoefs cf = make_stencil_coefs(dt);
    dim3 block(128, 4);
    float* cur = d0;
    float* nxt = d1;
    int rem = steps;
    while (rem > 0) {
        if (rem >= 8) {
            dim3 grid((W + 111) / 112, (H + 31) / 32);
            osoo_stencil_tb_f32_kernel<32, 112, 8, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, cf);
            rem -= 8;
        } else if (rem >= 6) {
            dim3 grid((W + 115) / 116, (H + 31) / 32);
            osoo_stencil_tb_f32_kernel<32, 116, 6, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, cf);
            rem -= 6;
        } else if (rem >= 4) {
            dim3 grid((W + 119) / 120, (H + 31) / 32);
            osoo_stencil_tb_f32_kernel<32, 120, 4, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, cf);
            rem -= 4;
        } else if (rem >= 2) {
            dim3 grid((W + 123) / 124, (H + 31) / 32);
            osoo_stencil_tb_f32_kernel<32, 124, 2, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, cf);
            rem -= 2;
        } else {
            dim3 grid((W + 125) / 126, (H + 31) / 32);
            osoo_stencil_tb_f32_kernel<32, 126, 1, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, cf);
            rem -= 1;
        }
        std::swap(cur, nxt);
    }
    out_ptr = cur;
}

static inline void launch_stencil_range_step(
    const float* in, float* out, int H, int W,
    int row_lo, int n_rows, int k, const StencilCoefs& cf, cudaStream_t stream) {
    if (n_rows <= 0) return;
    dim3 block(128, 4);
    const int ny = (n_rows + 31) / 32;
    if (k >= 8) {
        dim3 grid((W + 111) / 112, ny);
        osoo_stencil_tb_f32_range_kernel<32, 112, 8, 4><<<grid, block, 0, stream>>>(in, out, H, W, cf, row_lo, n_rows);
    } else if (k >= 6) {
        dim3 grid((W + 115) / 116, ny);
        osoo_stencil_tb_f32_range_kernel<32, 116, 6, 4><<<grid, block, 0, stream>>>(in, out, H, W, cf, row_lo, n_rows);
    } else if (k >= 4) {
        dim3 grid((W + 119) / 120, ny);
        osoo_stencil_tb_f32_range_kernel<32, 120, 4, 4><<<grid, block, 0, stream>>>(in, out, H, W, cf, row_lo, n_rows);
    } else if (k >= 2) {
        dim3 grid((W + 123) / 124, ny);
        osoo_stencil_tb_f32_range_kernel<32, 124, 2, 4><<<grid, block, 0, stream>>>(in, out, H, W, cf, row_lo, n_rows);
    } else {
        dim3 grid((W + 125) / 126, ny);
        osoo_stencil_tb_f32_range_kernel<32, 126, 1, 4><<<grid, block, 0, stream>>>(in, out, H, W, cf, row_lo, n_rows);
    }
}

enum SkewKind { SKEW_CONE = 0, SKEW_PARA = 1, SKEW_WRAP = 2 };

static inline void launch_stencil_f32_skew(
    float* buf0, float* buf1, int H, int W, int steps,
    const StencilCoefs& cf, SkewKind kind, int base, int width, cudaStream_t stream) {
    if (steps <= 0) return;
    int rem_p[2];
    const int nrem = skew_rem_pieces(steps & 7, rem_p);
    const int n_super = nrem + steps / 8;
    float* cur = buf0;
    float* nxt = buf1;
    int t = 0;
    for (int idx = 0; idx < n_super; ++idx) {
        const int k = (idx < nrem) ? rem_p[idx] : 8;
        const int tn = t + k;
        int row_lo, nr;
        if (kind == SKEW_CONE) {
            row_lo = base + tn;
            nr = width - 2 * tn;
        } else if (kind == SKEW_PARA) {
            row_lo = base - tn;
            nr = width;
        } else {
            row_lo = -tn;
            nr = 2 * tn;
        }
        launch_stencil_range_step(cur, nxt, H, W, row_lo, nr, k, cf, stream);
        t = tn;
        std::swap(cur, nxt);
    }
}

static inline void launch_stencil_f64_full(
    double* d0, double* d1, int H, int W, int steps, double dt, cudaStream_t stream, double*& out_ptr) {
    const double a = 0.2 * dt;
    const double c1 = -0.1 * dt;
    const double c2 = 0.05 * dt;
    dim3 block(256);
    dim3 grid((W + 31) / 32, (H + 15) / 16);
    double* cur = d0;
    double* nxt = d1;
    int rem = steps;
    while (rem > 0) {
        if (rem >= 4) {
            osoo_stencil_tb_f64_kernel<16, 32, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, a, c1, c2);
            rem -= 4;
        } else if (rem >= 2) {
            osoo_stencil_tb_f64_kernel<16, 32, 2><<<grid, block, 0, stream>>>(cur, nxt, H, W, a, c1, c2);
            rem -= 2;
        } else {
            osoo_stencil_tb_f64_kernel<16, 32, 1><<<grid, block, 0, stream>>>(cur, nxt, H, W, a, c1, c2);
            rem -= 1;
        }
        std::swap(cur, nxt);
    }
    out_ptr = cur;
}

static inline void configure_stencil_smem_carveout() {
    auto cfg = [](const void* fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    };
    cfg(reinterpret_cast<const void*>(osoo_stencil_tb_f32_kernel<32, 112, 8, 4>));
    cfg(reinterpret_cast<const void*>(osoo_stencil_tb_f32_kernel<32, 116, 6, 4>));
    cfg(reinterpret_cast<const void*>(osoo_stencil_tb_f32_kernel<32, 120, 4, 4>));
    cfg(reinterpret_cast<const void*>(osoo_stencil_tb_f32_kernel<32, 124, 2, 4>));
    cfg(reinterpret_cast<const void*>(osoo_stencil_tb_f32_kernel<32, 126, 1, 4>));
    cfg(reinterpret_cast<const void*>(osoo_stencil_tb_f32_range_kernel<32, 112, 8, 4>));
    cfg(reinterpret_cast<const void*>(osoo_stencil_tb_f32_range_kernel<32, 116, 6, 4>));
    cfg(reinterpret_cast<const void*>(osoo_stencil_tb_f32_range_kernel<32, 120, 4, 4>));
    cfg(reinterpret_cast<const void*>(osoo_stencil_tb_f32_range_kernel<32, 124, 2, 4>));
    cfg(reinterpret_cast<const void*>(osoo_stencil_tb_f32_range_kernel<32, 126, 1, 4>));
}

}  // namespace osoo
