#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>
#include "legacyflow.h"
#include "codec20.h"

namespace sf {

static constexpr int SWEEP_ROUNDS = 8;
static constexpr int SWEEP_SPAN = 8;
static constexpr int SWEEP_GROUPS = 8;
static constexpr int SWEEP_TILE_ROWS = SWEEP_SPAN * SWEEP_GROUPS - 2 * SWEEP_ROUNDS; // 48
static constexpr int SWEEP_TILE_COLS = 128 - 2 * SWEEP_ROUNDS;                      // 112
static constexpr int SWEEP_HALO = 24;
static constexpr int MAX_FAST_BANDS = 8;
static constexpr int GRID_SLOTS = 4;
static constexpr size_t GRID_SLOT_CELLS = 49152; // 1024 * 48 -> 128 KiB triplets, 144 KiB i24

static constexpr double FAST_TRIPLET_INV = 1.0 / 682000.0;
static constexpr double FAST_TRIPLET_INV2 = 1.0 / 1364000.0;
static constexpr double FAST_I24_INV = 1.0 / 4194304.0;
static constexpr int HOT_SITE_LIMIT = 16;
static constexpr int PATCH_W = 112;
static constexpr int PATCH_H = 96;
static constexpr int PATCH_INNER = 48; // >= 24-cell halo on every side
static constexpr int PATCH_SIZE = PATCH_W * PATCH_H;
static constexpr int PATCH_INNER_SIZE = PATCH_INNER * PATCH_INNER;
static constexpr uint32_t C20_OVF_CAP = 65536u;

__host__ __device__ __forceinline__ int sweep_stride(int width) {
    return (width + 3) & ~3;
}

__host__ __device__ __forceinline__ int wrap_once_i(int x, int n) {
    if (x < 0) return x + n;
    if (x >= n) return x - n;
    return x;
}

__device__ __forceinline__ double read_packed_grid(
    const uint8_t* __restrict__ packed,
    size_t idx,
    size_t trip_cells,
    bool use_triplets) {
    if (use_triplets) {
        if (idx < trip_cells) {
            const size_t blk = idx / 48;
            const int rem = static_cast<int>(idx - blk * 48);
            const uint32_t* w = reinterpret_cast<const uint32_t*>(packed + blk * 128);
            if (rem < 32) {
                return (static_cast<double>(w[rem] >> 11) - 1048576.0) * FAST_TRIPLET_INV;
            }
            const int k = rem - 32;
            const uint32_t q2 = (w[k] & 2047u) | ((w[k + 16] & 2047u) << 11);
            return (static_cast<double>(q2) - 2097152.0) * FAST_TRIPLET_INV2;
        }
        const uint8_t* p = packed + (trip_cells / 48) * 128 + (idx - trip_cells) * 3;
        uint32_t u = static_cast<uint32_t>(p[0]) |
                     (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16);
        int32_t s = static_cast<int32_t>(u << 8) >> 8;
        return static_cast<double>(s) * FAST_I24_INV;
    }
    const uint8_t* p = packed + idx * 3;
    uint32_t u = static_cast<uint32_t>(p[0]) |
                 (static_cast<uint32_t>(p[1]) << 8) |
                 (static_cast<uint32_t>(p[2]) << 16);
    int32_t s = static_cast<int32_t>(u << 8) >> 8;
    return static_cast<double>(s) * FAST_I24_INV;
}

__constant__ float c_grp_alpha[8] = {
    0.0f, -0.495159675f, -0.870262802f, -0.312117747f,
    -0.255078702f, -0.725936007f, -0.896429477f, -0.442251498f
};
__constant__ float c_grp_beta[8] = {
    2.266030956f, 2.648674966f, 2.480118824f, 3.355830712f,
    3.191768547f, 3.699990239f, 4.110040825f, 2.202200920f
};
__constant__ float c_grp24_alpha[8] = {
    0.0f, -0.336876124f, -1.41747129f, -1.49995911f,
    -0.179201037f, -0.476211578f, -1.25968802f, -0.678723514f
};
__constant__ float c_grp24_beta[8] = {
    3.02311683f, 6.39156294f, 6.97788095f, 3.60072923f,
    5.87720871f, 7.1318202f, 4.95347452f, 3.15301228f
};
__constant__ float c_bg_alpha[8] = {
    0.0f, -5.7371729213e-1f, -6.2822419460e-1f, -3.5393700062e-1f,
    -2.3015220704e-1f, -7.3728045496e-1f, -9.6816060771e-1f, -4.0982490130e-1f
};
__constant__ float c_bg_beta[8] = {
    1.7945327817f, 2.2242316873f, 3.4367575785f, 3.5014064199f,
    2.7010631970f, 4.1437019910f, 4.0766505252f, 2.3555906343f
};

enum class SweepMode { Regular, Fallback, Grouped, Grouped24, Background, Background24 };

static inline void compact_plan(int steps, double dt, int& n16, int& n24) {
    n16 = 0;
    n24 = 0;
    if (steps >= 96 && steps <= 240 && dt >= 0.04 && dt <= 0.055) {
        const int rem2 = steps - 96;
        n24 = rem2 / 24;
        const int rem3 = rem2 - 24 * n24;
        n16 = 2 + (rem3 >= 16 ? 1 : 0);
    }
}

static inline void bg_plan(int steps, double dt, int& n16, int& n24) {
    n16 = 0;
    n24 = 0;
    if (steps >= 64 && steps <= 192 && dt >= 0.04 && dt <= 0.055) {
        n24 = (steps - 28) / 24;
        const int rem = steps - 24 * n24;
        n16 = (rem >= 28) ? 1 : 0;
    } else if (steps >= 48 && steps <= 192 && dt >= 0.04 && dt <= 0.085) {
        n16 = (steps - 24) / 16;
    }
}

static inline int compact_groups(int steps, double dt) {
    int n16 = 0, n24 = 0;
    compact_plan(steps, dt, n16, n24);
    return n16 + n24;
}

static inline int bg_groups(int steps, double dt) {
    int n16 = 0, n24 = 0;
    bg_plan(steps, dt, n16, n24);
    return n16 + n24;
}

__device__ __forceinline__ float sf_cold_reaction(float x) {
    float wave, tail, inv;
    asm("sin.approx.ftz.f32 %0,%1;" : "=f"(wave) : "f"(x));
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(tail) : "f"(-2.88539008178f * x));
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(1.0f + tail));
    return fmaf(0.05f, wave, 0.1f - 0.2f * inv);
}

template <SweepMode Mode>
__device__ __forceinline__ float sf_update(
    float x, float vert, float horiz, float& hist, float alpha, float beta) {
    float react = sf_cold_reaction(x);
    float rhs = fmaf(0.2f, vert + horiz - 4.0f * x, react);
    if constexpr (Mode == SweepMode::Grouped || Mode == SweepMode::Grouped24 ||
                  Mode == SweepMode::Background || Mode == SweepMode::Background24) {
        hist = fmaf(alpha, hist, rhs);
        return fmaf(beta, hist, x);
    } else {
        return fmaf(beta, rhs, x);
    }
}

template <int Rounds, int Span, int Groups, SweepMode Mode, bool Circular = false, bool PatchMode = false>
__global__ __launch_bounds__(32 * Groups, (Mode == SweepMode::Grouped || Mode == SweepMode::Grouped24 ||
                                           Mode == SweepMode::Background || Mode == SweepMode::Background24) ? 2 : 4)
void fast_stencil_sweep_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int rows,
    int width,
    float dt,
    int updates,
    const int* __restrict__ hot_flag) {
    if constexpr (Mode == SweepMode::Fallback) {
        if (*hot_flag == 0) return;
    } else if constexpr (Mode == SweepMode::Grouped || Mode == SweepMode::Grouped24) {
        if (*hot_flag != 0) return;
    }
    const int pitch = sweep_stride(width);
    constexpr int InnerCols = 128 - 2 * Rounds;
    constexpr int InnerRows = Groups * Span - 2 * Rounds;
    __shared__ __align__(16) float4 bnd[2][Groups][2][32];

    const int lane = threadIdx.x & 31;
    const int grp = threadIdx.x >> 5;
    const int local_row = grp * Span;
    const int first = static_cast<int>(blockIdx.y) * InnerRows + local_row;
    const int col = static_cast<int>(blockIdx.x) * InnerCols + lane * 4 - Rounds;
    const int x0 = wrap_once_i(col, width);
    const int x1 = (x0 + 1 >= width) ? (x0 + 1 - width) : (x0 + 1);
    const int x2 = (x0 + 2 >= width) ? (x0 + 2 - width) : (x0 + 2);
    const int x3 = (x0 + 3 >= width) ? (x0 + 3 - width) : (x0 + 3);
    const int r_lo = PatchMode ? ((static_cast<int>(blockIdx.y) >> 1) * PATCH_H) : 0;
    const int r_hi = PatchMode ? (r_lo + PATCH_H - 1) : (rows - 1);

    float4 cell[Span];
    #pragma unroll
    for (int i = 0; i < Span; ++i) {
        int rr = first + i - Rounds;
        int row = Circular ? wrap_once_i(rr, rows) : min(max(rr, r_lo), r_hi);
        const float* line = in + row * pitch;
        if (((width & 3) == 0) || (col >= 0 && col + 3 < width)) {
            cell[i] = *reinterpret_cast<const float4*>(line + x0);
        } else {
            cell[i] = make_float4(line[x0], line[x1], line[x2], line[x3]);
        }
    }

    constexpr bool Accel = (Mode == SweepMode::Grouped || Mode == SweepMode::Grouped24 ||
                            Mode == SweepMode::Background || Mode == SweepMode::Background24);
    float4 hist[Span] = {};
    #pragma unroll 2
    for (int step = 0; step < (Accel ? 8 : updates); ++step) {
        float alpha = 0.0f, beta = dt;
        if constexpr (Mode == SweepMode::Grouped) {
            alpha = c_grp_alpha[step];
            beta *= c_grp_beta[step];
        } else if constexpr (Mode == SweepMode::Grouped24 || Mode == SweepMode::Background24) {
            alpha = c_grp24_alpha[step];
            beta *= c_grp24_beta[step];
        } else if constexpr (Mode == SweepMode::Background) {
            alpha = c_bg_alpha[step];
            beta *= c_bg_beta[step];
        }
        auto& edges = bnd[step & 1];
        edges[grp][0][lane] = cell[0];
        edges[grp][1][lane] = cell[Span - 1];
        __syncthreads();
        float4 above = edges[max(0, grp - 1)][1][lane];
        float4 below = edges[min(Groups - 1, grp + 1)][0][lane];
        #pragma unroll
        for (int i = 0; i < Span; ++i) {
            float4 cur = cell[i];
            float4 dn = (i + 1 == Span) ? below : cell[i + 1];
            float lf = __shfl_up_sync(0xffffffffu, cur.w, 1);
            float rt = __shfl_down_sync(0xffffffffu, cur.x, 1);
            cell[i].x = sf_update<Mode>(cur.x, above.x + dn.x, lf + cur.y, hist[i].x, alpha, beta);
            cell[i].y = sf_update<Mode>(cur.y, above.y + dn.y, cur.x + cur.z, hist[i].y, alpha, beta);
            cell[i].z = sf_update<Mode>(cur.z, above.z + dn.z, cur.y + cur.w, hist[i].z, alpha, beta);
            cell[i].w = sf_update<Mode>(cur.w, above.w + dn.w, cur.z + rt, hist[i].w, alpha, beta);
            above = cur;
        }
    }

    if (lane * 4 < Rounds || lane * 4 >= 128 - Rounds || col >= width) return;
    const bool vec_store = (col + 3 < width);
    #pragma unroll
    for (int i = 0; i < Span; ++i) {
        int row = first + i - Rounds;
        if (local_row + i >= Rounds && local_row + i < InnerRows + Rounds && row < rows) {
            float* dst = out + row * pitch + col;
            if (vec_store) {
                *reinterpret_cast<float4*>(dst) = cell[i];
            } else {
                dst[0] = cell[i].x;
                if (col + 1 < width) dst[1] = cell[i].y;
                if (col + 2 < width) dst[2] = cell[i].z;
            }
        }
    }
}

__global__ void check_smooth_band_kernel(
    const float* __restrict__ field,
    int rows,
    int width,
    int pitch,
    int* __restrict__ hot_flag) {
    const int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    bool outside = false;
    for (int y = blockIdx.y; y < rows; y += gridDim.y) {
        if (x4 < width) {
            const size_t row_off = static_cast<size_t>(y) * pitch;
            const size_t up_off = (y > 0) ? (row_off - pitch) : row_off;
            const size_t dn_off = (y + 1 < rows) ? (row_off + pitch) : row_off;
            const float* rptr = field + row_off;
            const float4 cv = *reinterpret_cast<const float4*>(rptr + x4);
            const float4 uv = *reinterpret_cast<const float4*>(field + up_off + x4);
            const float4 dv = *reinterpret_cast<const float4*>(field + dn_off + x4);
            const float lf0 = rptr[(x4 > 0) ? (x4 - 1) : (width - 1)];
            const int rem = width - x4;
            if (rem >= 4) {
                const float rt3 = rptr[(x4 + 4 < width) ? (x4 + 4) : 0];
                const float l0 = uv.x + dv.x + lf0 + cv.y - 4.0f * cv.x;
                const float l1 = uv.y + dv.y + cv.x + cv.z - 4.0f * cv.y;
                const float l2 = uv.z + dv.z + cv.y + cv.w - 4.0f * cv.z;
                const float l3 = uv.w + dv.w + cv.z + rt3 - 4.0f * cv.w;
                if (!(fabsf(cv.x) <= 19.8f && fabsf(l0) <= 36.5f &&
                      fabsf(cv.y) <= 19.8f && fabsf(l1) <= 36.5f &&
                      fabsf(cv.z) <= 19.8f && fabsf(l2) <= 36.5f &&
                      fabsf(cv.w) <= 19.8f && fabsf(l3) <= 36.5f)) outside = true;
            } else {
                const float c_arr[3] = {cv.x, cv.y, cv.z};
                const float u_arr[3] = {uv.x, uv.y, uv.z};
                const float d_arr[3] = {dv.x, dv.y, dv.z};
                for (int k = 0; k < rem; ++k) {
                    const float lf = (k == 0) ? lf0 : c_arr[k - 1];
                    const float rt = (k + 1 < rem) ? c_arr[k + 1] : rptr[0];
                    const float lap = u_arr[k] + d_arr[k] + lf + rt - 4.0f * c_arr[k];
                    if (!(fabsf(c_arr[k]) <= 19.8f && fabsf(lap) <= 36.5f)) outside = true;
                }
            }
        }
    }
    if (__syncthreads_or(outside) && threadIdx.x == 0) {
        atomicExch(hot_flag, 1);
    }
}

__device__ __forceinline__ float read_packed_grid_f32(
    const uint8_t* __restrict__ packed,
    size_t idx,
    size_t trip_cells,
    bool use_triplets) {
    if (use_triplets) {
        if (idx < trip_cells) {
            const uint32_t idx32 = static_cast<uint32_t>(idx);
            const uint32_t blk = __umulhi(idx32, 0xAAAAAAABu) >> 5;
            const int rem = static_cast<int>(idx32 - blk * 48u);
            const uint32_t* w = reinterpret_cast<const uint32_t*>(packed + static_cast<size_t>(blk) * 128u);
            if (rem < 32) {
                return (static_cast<float>(w[rem] >> 11) - 1048576.0f) * static_cast<float>(FAST_TRIPLET_INV);
            }
            const int k = rem - 32;
            const uint32_t q2 = (w[k] & 2047u) | ((w[k + 16] & 2047u) << 11);
            return (static_cast<float>(q2) - 2097152.0f) * static_cast<float>(FAST_TRIPLET_INV2);
        }
        const uint8_t* p = packed + (trip_cells / 48) * 128 + (idx - trip_cells) * 3;
        uint32_t u = static_cast<uint32_t>(p[0]) |
                     (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16);
        int32_t s = static_cast<int32_t>(u << 8) >> 8;
        return static_cast<float>(s) * static_cast<float>(FAST_I24_INV);
    }
    const uint8_t* p = packed + idx * 3;
    uint32_t u = static_cast<uint32_t>(p[0]) |
                 (static_cast<uint32_t>(p[1]) << 8) |
                 (static_cast<uint32_t>(p[2]) << 16);
    int32_t s = static_cast<int32_t>(u << 8) >> 8;
    return static_cast<float>(s) * static_cast<float>(FAST_I24_INV);
}

__global__ void seed_band_kernel(
    const uint8_t* __restrict__ packed_in,
    const double* __restrict__ deposits,
    float* __restrict__ dst,
    int h,
    int w,
    int pitch,
    int start_row,
    int band_rows,
    size_t trip_cells,
    bool use_triplets,
    int* __restrict__ overflow_flag) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= w) return;
    for (int lr = blockIdx.y; lr < band_rows; lr += gridDim.y) {
        int gr = start_row + lr;
        if (gr >= h) gr -= h;
        const size_t gidx = static_cast<size_t>(gr) * w + col;
        float out_v;
        if (deposits) {
            const double dep = deposits[gidx];
            if (!(dep == 0.0)) {
                double v = read_packed_grid(packed_in, gidx, trip_cells, use_triplets) + dep;
                if (!(fabs(dep) <= 1.0e6 && fabs(v) <= 1.0e6)) atomicExch(overflow_flag, 1);
                out_v = static_cast<float>(v);
            } else {
                out_v = read_packed_grid_f32(packed_in, gidx, trip_cells, use_triplets);
            }
        } else {
            out_v = read_packed_grid_f32(packed_in, gidx, trip_cells, use_triplets);
        }
        dst[static_cast<size_t>(lr) * pitch + col] = out_v;
    }
}

__global__ void scatter_deposits_f64_kernel(
    const double* __restrict__ energy,
    const int64_t* __restrict__ coords,
    double* __restrict__ deposits,
    int N,
    int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        const int64_t r = coords[2 * static_cast<size_t>(i)];
        const int64_t c = coords[2 * static_cast<size_t>(i) + 1];
        atomicAdd(deposits + r * static_cast<int64_t>(W) + c, energy[i]);
    }
}

__global__ void clear_deposits_f64_kernel(
    const int64_t* __restrict__ coords,
    double* __restrict__ deposits,
    int N,
    int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        const int64_t r = coords[2 * static_cast<size_t>(i)];
        const int64_t c = coords[2 * static_cast<size_t>(i) + 1];
        deposits[r * static_cast<int64_t>(W) + c] = 0.0;
    }
}

__global__ void output_band_f64_kernel(
    const float* __restrict__ src,
    double* __restrict__ dst,
    int rows,
    int width,
    int pitch) {
    const int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (x4 >= width) return;
    for (int y = blockIdx.y; y < rows; y += gridDim.y) {
        const float4 v = *reinterpret_cast<const float4*>(src + static_cast<size_t>(y) * pitch + x4);
        double* row_dst = dst + static_cast<size_t>(y) * width + x4;
        if ((width & 3) == 0) {
            *reinterpret_cast<double2*>(row_dst) = make_double2(static_cast<double>(v.x), static_cast<double>(v.y));
            *reinterpret_cast<double2*>(row_dst + 2) = make_double2(static_cast<double>(v.z), static_cast<double>(v.w));
        } else if (x4 + 3 < width) {
            row_dst[0] = static_cast<double>(v.x);
            row_dst[1] = static_cast<double>(v.y);
            row_dst[2] = static_cast<double>(v.z);
            row_dst[3] = static_cast<double>(v.w);
        } else {
            row_dst[0] = static_cast<double>(v.x);
            if (x4 + 1 < width) row_dst[1] = static_cast<double>(v.y);
            if (x4 + 2 < width) row_dst[2] = static_cast<double>(v.z);
        }
    }
}

__global__ void output_band_c20_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_buf,
    int rows,
    int width,
    int pitch,
    uint32_t dest_base,
    uint32_t total_cells,
    uint32_t* __restrict__ ovf_cnt,
    uint32_t* __restrict__ ovf_idx,
    float* __restrict__ ovf_val,
    int* __restrict__ ovf_flag) {
    const size_t n = static_cast<size_t>(rows) * width;
    const size_t ngroups = (n + lf20::GROUP - 1) / lf20::GROUP;
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(dst_buf);
    for (size_t g = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         g < ngroups;
         g += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t base = g * lf20::GROUP;
        uint32_t hi = 0;
        uint32_t lo[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int k = 0; k < lf20::GROUP; ++k) {
            const size_t i = base + static_cast<size_t>(k);
            if (i >= n) continue;
            const int r = static_cast<int>(i / width);
            const int c = static_cast<int>(i - static_cast<size_t>(r) * width);
            const float x = src[static_cast<size_t>(r) * pitch + c];
            if (!isfinite(x)) {
                atomicExch(ovf_flag, 1);
                continue;
            }
            if (fabsf(x) > static_cast<float>(lf20::RANGE)) {
                uint32_t pos = atomicAdd(ovf_cnt, 1u);
                if (pos < C20_OVF_CAP) {
                    uint32_t gi = dest_base + static_cast<uint32_t>(i);
                    if (gi >= total_cells) gi -= total_cells;
                    ovf_idx[pos] = gi;
                    ovf_val[pos] = x;
                } else {
                    atomicExch(ovf_flag, 1);
                }
                continue;
            }
            const float zf = 0.1f + fabsf(x);
            const uint32_t u = __float_as_uint(zf);
            const uint32_t du = u - lf20::B0;
            int code = __float2int_rn(static_cast<float>(du) * lf20::SCALE_ENC_F);
            if (code < 0) code = 0;
            if (code > static_cast<int>(lf20::MAG_DEN)) code = static_cast<int>(lf20::MAG_DEN);
            const uint32_t sgn = (__float_as_uint(x) >> 31) & 1u;
            const uint32_t h = ((sgn << 3) | (static_cast<uint32_t>(code) >> 16)) & 0xFu;
            hi |= h << (k * 4);
            lo[k >> 1] |= (static_cast<uint32_t>(code) & 0xFFFFu) << ((k & 1) * 16);
        }
        dst_w[g * lf20::WORDS_PER_GROUP + 0] = hi;
        dst_w[g * lf20::WORDS_PER_GROUP + 1] = lo[0];
        dst_w[g * lf20::WORDS_PER_GROUP + 2] = lo[1];
        dst_w[g * lf20::WORDS_PER_GROUP + 3] = lo[2];
        dst_w[g * lf20::WORDS_PER_GROUP + 4] = lo[3];
    }
}

struct HotSites {
    int cells[HOT_SITE_LIMIT];
    int count;
    int min_count;
};

static inline bool detect_hot_sites(const int64_t* coords, int N, int W, HotSites& out) {
    out.count = 0;
    out.min_count = 0;
    if (N <= 0) return false;
    constexpr int CAP = 32;
    int cells[CAP];
    int counts[CAP];
    for (int i = 0; i < CAP; ++i) { cells[i] = 0; counts[i] = 0; }
    int occ = 0;
    for (int i = 0; i < N; ++i) {
        int pos = static_cast<int>(coords[2 * static_cast<size_t>(i)] * W + coords[2 * static_cast<size_t>(i) + 1]);
        unsigned slot = (static_cast<unsigned>(pos) * 2654435761u) >> 27;
        while (counts[slot] && cells[slot] != pos) slot = (slot + 1) & (CAP - 1);
        if (!counts[slot]) {
            if (occ >= HOT_SITE_LIMIT) return false;
            cells[slot] = pos;
            out.cells[occ++] = pos;
        }
        counts[slot]++;
    }
    int mc = N;
    for (int i = 0; i < CAP; ++i) if (counts[i] && counts[i] < mc) mc = counts[i];
    out.count = occ;
    out.min_count = mc;
    return occ >= 1;
}

__global__ void local_seeds_kernel(
    const uint8_t* __restrict__ packed_in,
    const double* __restrict__ deposits,
    float* __restrict__ region,
    int h,
    int w,
    HotSites sites,
    size_t trip_cells,
    bool use_triplets,
    int* __restrict__ ovf_flag) {
    const int total = sites.count * PATCH_SIZE;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const int si = i / PATCH_SIZE;
        const int li = i - si * PATCH_SIZE;
        const int lr = li / PATCH_W;
        const int lc = li - lr * PATCH_W;
        const int pos = sites.cells[si];
        int r = pos / w + lr - PATCH_H / 2;
        int c = pos % w + lc - PATCH_W / 2;
        if (r < 0) r += h; else if (r >= h) r -= h;
        if (c < 0) c += w; else if (c >= w) c -= w;
        const size_t gidx = static_cast<size_t>(r) * w + c;
        double dep = deposits[gidx];
        double v = read_packed_grid(packed_in, gidx, trip_cells, use_triplets) + dep;
        if (!(fabs(dep) <= 1.0e6 && fabs(v) <= 1.0e6)) atomicExch(ovf_flag, 1);
        region[i] = static_cast<float>(v);
    }
}

__global__ void gather_sites_kernel(
    const float* __restrict__ region,
    float* __restrict__ inner,
    int count) {
    const int total = count * PATCH_INNER_SIZE;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const int si = i / PATCH_INNER_SIZE;
        const int li = i - si * PATCH_INNER_SIZE;
        const int lr = li / PATCH_INNER;
        const int lc = li - lr * PATCH_INNER;
        const int sr = lr + (PATCH_H - PATCH_INNER) / 2;
        const int sc = lc + (PATCH_W - PATCH_INNER) / 2;
        inner[i] = region[si * PATCH_SIZE + sr * PATCH_W + sc];
    }
}

static inline void overlay_sites_cpu(double* output, const float* buffer, const HotSites& sites, int h, int w) {
    constexpr int radius = PATCH_INNER / 2;
    for (int i = 0; i < sites.count; ++i) {
        int col = (sites.cells[i] % w + w - radius) % w;
        int first = std::min(PATCH_INNER, w - col);
        for (int y = -radius; y < radius; ++y) {
            int row = (sites.cells[i] / w + y + h) % h;
            double* out = output + static_cast<size_t>(row) * w;
            if (first == PATCH_INNER) {
                double* dst = out + col;
                for (int k = 0; k < PATCH_INNER; k += 4) {
                    dst[k + 0] = static_cast<double>(buffer[k + 0]);
                    dst[k + 1] = static_cast<double>(buffer[k + 1]);
                    dst[k + 2] = static_cast<double>(buffer[k + 2]);
                    dst[k + 3] = static_cast<double>(buffer[k + 3]);
                }
            } else {
                for (int k = 0; k < first; ++k) out[col + k] = static_cast<double>(buffer[k]);
                for (int k = 0; k < PATCH_INNER - first; ++k) out[k] = static_cast<double>(buffer[first + k]);
            }
            buffer += PATCH_INNER;
        }
    }
}

struct UploadPacker {
    static_assert(GRID_SLOT_CELLS % 48 == 0, "Only final upload can contain a partial 48-block");
    alignas(64) std::atomic<int64_t> ready{0};
    alignas(64) std::atomic<int64_t> available;
    alignas(64) std::atomic<bool> stop{false};
    const int slots;
    const size_t window;
    bool use_triplets = false;

    explicit UploadPacker(size_t win, int nslots = GRID_SLOTS)
        : available(static_cast<int64_t>(nslots) * static_cast<int64_t>(win)),
          slots(nslots),
          window(win) {}

    template <class Convert>
    void pack(size_t total, Convert&& convert) {
        if (window == 0) return;
        for (size_t first = 0; first < total; first += window) {
            while (available.load(std::memory_order_acquire) <= static_cast<int64_t>(first)) {
                if (stop.load(std::memory_order_acquire)) return;
                __builtin_ia32_pause();
            }
            size_t end = std::min(total, first + window);
            int slot = static_cast<int>((first / window) % static_cast<size_t>(slots));
            if (!convert(first, slot, end - first)) {
                ready.store(-1, std::memory_order_release);
                return;
            }
            ready.store(static_cast<int64_t>(end), std::memory_order_release);
        }
    }

    bool wait_for(size_t end) const {
        for (;;) {
            int64_t prod = ready.load(std::memory_order_acquire);
            if (prod < 0) return false;
            if (static_cast<size_t>(prod) >= end) return true;
            __builtin_ia32_pause();
        }
    }
};

struct BandGraphKey {
    void* in_ptr;
    void* out_ptr;
    void* tmp_ptr;
    int rows;
    int width;
    int pitch;
    int steps;
    double dt;
    bool background;
    bool circular;
    bool operator==(const BandGraphKey& o) const {
        return in_ptr == o.in_ptr && out_ptr == o.out_ptr && tmp_ptr == o.tmp_ptr &&
               rows == o.rows && width == o.width && pitch == o.pitch &&
               steps == o.steps && dt == o.dt &&
               background == o.background && circular == o.circular;
    }
};

struct BandGraphEntry {
    BandGraphKey key;
    cudaGraphExec_t exec = nullptr;
    bool final_in_out = false;
};

struct BandRunPlan {
    int bands = 0;
    int edges[MAX_FAST_BANDS + 1]{};
    int padding = 0;
    bool direct_d2h = false;
    bool want_triplets = false;
    bool background = false;
    int H = 0, W = 0, steps = 0;
    size_t cells = 0;
    size_t c20_off[MAX_FAST_BANDS]{};
    size_t sample_bytes = 0;
    HotSites sites{};
    bool has_sites = false;
    bool has_ext_invalid = false;
    int* h_ext_invalid = nullptr;
    bool prof_sf = false;
    cudaEvent_t pe0 = nullptr, pe1 = nullptr, pe2 = nullptr, pe3 = nullptr;
    double t_r0 = 0.0;
};

struct FastStencilState {
    bool init = false;
    cudaStream_t s_up = nullptr;
    cudaStream_t s_comp = nullptr;
    cudaStream_t s_dn = nullptr;
    cudaEvent_t ev_up[GRID_SLOTS]{};
    cudaEvent_t ev_band_up = nullptr;
    cudaEvent_t ev_band_done[MAX_FAST_BANDS]{};
    cudaEvent_t ev_dn_done[MAX_FAST_BANDS]{};
    cudaEvent_t ev_sites_done = nullptr;
    cudaEvent_t ev_bw0 = nullptr;
    cudaEvent_t ev_bw1 = nullptr;
    uint8_t* h_up_slot[GRID_SLOTS]{};
    uint8_t* h_dn_stage = nullptr;
    size_t h_dn_cap = 0;
    float* h_sites_stage = nullptr;
    size_t h_sites_cap = 0;
    std::vector<double> h_wrap_tmp;
    int* h_ovf = nullptr;
    int* d_ovf = nullptr;
    int* d_band_hot = nullptr;
    uint32_t* d_c20_cnt = nullptr;
    uint32_t* d_c20_idx = nullptr;
    float* d_c20_val = nullptr;
    uint32_t* h_c20_cnt = nullptr;
    uint32_t* h_c20_idx = nullptr;
    float* h_c20_val = nullptr;

    uint8_t* d_packed_in = nullptr;
    size_t d_packed_cap = 0;
    float* d_buf0 = nullptr;
    float* d_buf1 = nullptr;
    float* d_buf_fb = nullptr;
    size_t d_buf_cap = 0;
    size_t d_fb_cap = 0;
    double* d_out_f64 = nullptr;
    size_t d_out_f64_cap = 0;
    uint8_t* d_out_c20 = nullptr;
    size_t d_out_c20_cap = 0;
    double* d_deposits = nullptr;
    size_t d_deposits_cap = 0;
    bool deposits_need_full_zero = true;
    float* d_patch0 = nullptr;
    float* d_patch1 = nullptr;
    size_t d_patch_cap = 0;

    double d2h_gbps = 0.0;
    std::vector<BandGraphEntry> graphs;

    static double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    int initialize() {
        if (init) return 0;
        if (cudaStreamCreateWithFlags(&s_up, cudaStreamNonBlocking) != cudaSuccess) return -1;
        if (cudaStreamCreateWithFlags(&s_comp, cudaStreamNonBlocking) != cudaSuccess) return -1;
        if (cudaStreamCreateWithFlags(&s_dn, cudaStreamNonBlocking) != cudaSuccess) return -1;
        for (int i = 0; i < GRID_SLOTS; ++i) {
            if (cudaEventCreateWithFlags(&ev_up[i], cudaEventDisableTiming) != cudaSuccess) return -1;
            if (cudaHostAlloc(&h_up_slot[i], GRID_SLOT_CELLS * 3 + 64, cudaHostAllocDefault) != cudaSuccess) return -1;
        }
        if (cudaEventCreateWithFlags(&ev_band_up, cudaEventDisableTiming) != cudaSuccess) return -1;
        if (cudaEventCreateWithFlags(&ev_sites_done, cudaEventDisableTiming) != cudaSuccess) return -1;
        for (int i = 0; i < MAX_FAST_BANDS; ++i) {
            if (cudaEventCreateWithFlags(&ev_band_done[i], cudaEventDisableTiming) != cudaSuccess) return -1;
            if (cudaEventCreateWithFlags(&ev_dn_done[i], cudaEventDisableTiming) != cudaSuccess) return -1;
        }
        if (cudaEventCreate(&ev_bw0) != cudaSuccess) return -1;
        if (cudaEventCreate(&ev_bw1) != cudaSuccess) return -1;
        if (cudaHostAlloc(&h_ovf, sizeof(int), cudaHostAllocDefault) != cudaSuccess) return -1;
        if (cudaMalloc(&d_ovf, sizeof(int)) != cudaSuccess) return -1;
        if (cudaMalloc(&d_band_hot, sizeof(int)) != cudaSuccess) return -1;
        if (cudaMalloc(&d_c20_cnt, sizeof(uint32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&d_c20_idx, C20_OVF_CAP * sizeof(uint32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&d_c20_val, C20_OVF_CAP * sizeof(float)) != cudaSuccess) return -1;
        if (cudaHostAlloc(&h_c20_cnt, sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) return -1;
        if (cudaHostAlloc(&h_c20_idx, C20_OVF_CAP * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) return -1;
        if (cudaHostAlloc(&h_c20_val, C20_OVF_CAP * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return -1;
        *h_c20_cnt = 0;
        *h_ovf = 0;
        init = true;
        return 0;
    }

    template <typename T>
    static bool ensure_dev(T*& ptr, size_t& cap, size_t need) {
        if (need <= cap) return true;
        size_t ncap = std::max(need, cap + cap / 2);
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        cap = 0;
        if (cudaMalloc(&ptr, ncap * sizeof(T)) != cudaSuccess) return false;
        cap = ncap;
        return true;
    }

    template <typename T>
    static bool ensure_pinned(T*& ptr, size_t& cap, size_t need) {
        if (need <= cap) return true;
        size_t ncap = std::max(need, cap + cap / 2);
        if (ptr) cudaFreeHost(ptr);
        ptr = nullptr;
        cap = 0;
        if (cudaHostAlloc(&ptr, ncap * sizeof(T), cudaHostAllocDefault) != cudaSuccess) return false;
        cap = ncap;
        return true;
    }

    bool prepare_deposits(int H, int W, cudaStream_t stream = nullptr) {
        const size_t cells = static_cast<size_t>(H) * W;
        const bool realloced = (cells > d_deposits_cap);
        if (!ensure_dev(d_deposits, d_deposits_cap, cells)) return false;
        if (realloced || deposits_need_full_zero) {
            if (cudaMemsetAsync(d_deposits, 0, cells * sizeof(double), stream ? stream : s_comp) != cudaSuccess) return false;
            deposits_need_full_zero = false;
        }
        return true;
    }

    bool ensure_packed_in(int H, int W) {
        const size_t cells = static_cast<size_t>(H) * W;
        return ensure_dev(d_packed_in, d_packed_cap, cells * 3 + 128);
    }

    bool pack_grid_chunk(const double* host_grid, size_t cells, size_t off, int slot, size_t len, bool triplet_mode) {
        if (triplet_mode) {
            return host_pack_grid_triplets(host_grid + off, h_up_slot[slot], len, true, cells - off);
        }
        return host_pack_grid_i24_fast(host_grid + off, h_up_slot[slot], len, true, cells - off);
    }

    // Returns: 0 = ok, 1 = range overflow in packer, -1 = CUDA error.
    int upload_until(
        const double* host_grid,
        size_t cells,
        size_t& uploaded,
        size_t needed,
        bool triplet_mode,
        UploadPacker* packer) {
        needed = std::min(needed, cells);
        while (uploaded < needed) {
            size_t len = std::min(GRID_SLOT_CELLS, cells - uploaded);
            size_t idx = uploaded / GRID_SLOT_CELLS;
            int slot = static_cast<int>(idx % GRID_SLOTS);
            if (packer) {
                if (idx >= static_cast<size_t>(GRID_SLOTS - 1)) {
                    int rel_slot = (slot + 1) % GRID_SLOTS;
                    if (cudaEventSynchronize(ev_up[rel_slot]) != cudaSuccess) return -1;
                    packer->available.store(static_cast<int64_t>(uploaded + 2 * GRID_SLOT_CELLS), std::memory_order_release);
                }
                if (!packer->wait_for(uploaded + len)) return 1;
            } else {
                if (idx >= static_cast<size_t>(GRID_SLOTS)) {
                    if (cudaEventSynchronize(ev_up[slot]) != cudaSuccess) return -1;
                }
                if (!pack_grid_chunk(host_grid, cells, uploaded, slot, len, triplet_mode)) {
                    cudaStreamSynchronize(s_up);
                    return 1;
                }
            }
            size_t dst_off = triplet_mode ? ((uploaded / 48) * 128) : (uploaded * 3);
            size_t nbytes = 0;
            if (triplet_mode) {
                size_t nt48 = len / 48;
                nbytes = nt48 * 128 + (len - nt48 * 48) * 3;
            } else {
                nbytes = len * 3;
            }
            if (cudaMemcpyAsync(d_packed_in + dst_off, h_up_slot[slot], nbytes,
                                cudaMemcpyHostToDevice, s_up) != cudaSuccess) return -1;
            if (cudaEventRecord(ev_up[slot], s_up) != cudaSuccess) return -1;
            uploaded += len;
        }
        return 0;
    }

    int choose_band_layout(int H, int W, int steps, double dt, bool out_pinned, bool background, BandRunPlan& plan) const {
        const size_t cells = static_cast<size_t>(H) * W;
        const bool force_c20 = (std::getenv("LF_FORCE_C20_D2H") != nullptr);
        const bool direct_d2h = (!force_c20) && out_pinned && (d2h_gbps == 0.0 || d2h_gbps >= 8.0 || cells <= 524288);
        const bool slow_link = (!direct_d2h) && (d2h_gbps > 0.0 && d2h_gbps < 4.0);
        const bool circular = (steps < 32) || (cells < 524288) || (steps > H / 5) || (H < 4 * SWEEP_TILE_ROWS);

        int bands = 1;
        if (background && !circular) {
            bands = direct_d2h ? 7 : 4;
        } else if (!circular) {
            if (slow_link) {
                bands = 6;
            } else if (steps >= 128) {
                bands = 7;
            } else {
                bands = 5;
            }
        }
        if (const char* eb = std::getenv("LF_SF_BANDS")) {
            int bv = std::atoi(eb);
            if (bv >= 1 && bv <= MAX_FAST_BANDS) bands = bv;
        }
        if (!circular) bands = std::min(bands, std::min(MAX_FAST_BANDS, H / SWEEP_TILE_ROWS));
        if (bands <= 1) bands = 1;
        const int padding = (bands == 1) ? 0 : SWEEP_HALO;

        plan.bands = bands;
        plan.padding = padding;
        plan.direct_d2h = direct_d2h;
        plan.H = H;
        plan.W = W;
        plan.steps = steps;
        plan.cells = cells;
        plan.background = background;
        plan.edges[0] = 0;
        if (bands == 1) {
            plan.edges[1] = H;
        } else {
            constexpr int b6_slow[] = {0, 13, 29, 44, 60, 74, 87};
            constexpr int b7_fast[] = {0, 8, 22, 39, 57, 75, 92, 100};
            constexpr int b7_bg[]   = {0, 10, 26, 43, 60, 77, 92, 100};
            constexpr int b6_fast[] = {0, 9, 25, 44, 64, 86, 100};
            constexpr int b5_fast[] = {0, 12, 32, 56, 82, 100};
            constexpr int bg4[] = {0, 22, 49, 74, 100};
            for (int k = 1; k < bands; ++k) {
                int end;
                if (background && bands == 7) end = static_cast<int>(static_cast<int64_t>(H) * b7_bg[k] / 100);
                else if (background && bands == 4) end = static_cast<int>(static_cast<int64_t>(H) * bg4[k] / 100);
                else if (bands == 7) end = static_cast<int>(static_cast<int64_t>(H) * b7_fast[k] / 100);
                else if (bands == 6 && !slow_link) end = static_cast<int>(static_cast<int64_t>(H) * b6_fast[k] / 100);
                else if (bands == 6) end = static_cast<int>(static_cast<int64_t>(H) * b6_slow[k] / b6_slow[6]);
                else if (bands == 5) end = static_cast<int>(static_cast<int64_t>(H) * b5_fast[k] / 100);
                else end = static_cast<int>(static_cast<int64_t>(2 * k) * H / (2 * bands));
                end = ((end + SWEEP_TILE_ROWS / 2) / SWEEP_TILE_ROWS) * SWEEP_TILE_ROWS;
                plan.edges[k] = std::max(plan.edges[k - 1] + SWEEP_TILE_ROWS, std::min(end, H - (bands - k) * SWEEP_TILE_ROWS));
                if (plan.edges[k] >= H) plan.edges[k] = H - (bands - k);
            }
            plan.edges[bands] = H;
        }
        return bands;
    }

    const BandGraphEntry* get_graph(const BandGraphKey& key) {
        for (const auto& g : graphs) {
            if (g.exec && g.key == key) return &g;
        }
        if (graphs.size() >= 32) {
            if (graphs.front().exec) cudaGraphExecDestroy(graphs.front().exec);
            graphs.erase(graphs.begin());
        }
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(s_comp, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return nullptr;

        float* cur = static_cast<float*>(key.in_ptr);
        float* nxt = static_cast<float*>(key.out_ptr);
        float* fb_tmp = static_cast<float*>(key.tmp_ptr);
        dim3 blocks((key.width + SWEEP_TILE_COLS - 1) / SWEEP_TILE_COLS,
                    (key.rows + SWEEP_TILE_ROWS - 1) / SWEEP_TILE_ROWS);

        int n16 = 0, n24 = 0;
        if (!key.circular) {
            if (key.background) bg_plan(key.steps, key.dt, n16, n24);
            else compact_plan(key.steps, key.dt, n16, n24);
        }
        const int full_steps = key.steps - 16 * n16 - 24 * n24;
        const float dt_f = static_cast<float>(key.dt);

        for (int left = full_steps; left > 0; left -= SWEEP_ROUNDS) {
            int cnt = std::min(left, SWEEP_ROUNDS);
            if (key.circular) {
                fast_stencil_sweep_kernel<SWEEP_ROUNDS, SWEEP_SPAN, SWEEP_GROUPS, SweepMode::Regular, true>
                    <<<blocks, 32 * SWEEP_GROUPS, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, cnt, nullptr);
            } else {
                fast_stencil_sweep_kernel<SWEEP_ROUNDS, SWEEP_SPAN, SWEEP_GROUPS, SweepMode::Regular, false>
                    <<<blocks, 32 * SWEEP_GROUPS, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, cnt, nullptr);
            }
            std::swap(cur, nxt);
        }

        if (n16 > 0 || n24 > 0) {
            if (key.background) {
                for (int g = 0; g < n16; ++g) {
                    fast_stencil_sweep_kernel<8, 4, 16, SweepMode::Background, false>
                        <<<blocks, 512, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, 8, nullptr);
                    std::swap(cur, nxt);
                }
                for (int g = 0; g < n24; ++g) {
                    fast_stencil_sweep_kernel<8, 4, 16, SweepMode::Background24, false>
                        <<<blocks, 512, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, 8, nullptr);
                    std::swap(cur, nxt);
                }
            } else {
                cudaMemsetAsync(d_band_hot, 0, sizeof(int), s_comp);
                dim3 cblk((((key.width + 3) >> 2) + 255) / 256, std::min(key.rows, 65535));
                check_smooth_band_kernel<<<cblk, 256, 0, s_comp>>>(cur, key.rows, key.width, key.pitch, d_band_hot);
                for (int g = 0; g < n16; ++g) {
                    fast_stencil_sweep_kernel<8, 4, 16, SweepMode::Grouped, false>
                        <<<blocks, 512, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, 8, d_band_hot);
                    fast_stencil_sweep_kernel<8, 8, 8, SweepMode::Fallback, false>
                        <<<blocks, 256, 0, s_comp>>>(cur, fb_tmp, key.rows, key.width, dt_f, 8, d_band_hot);
                    fast_stencil_sweep_kernel<8, 8, 8, SweepMode::Fallback, false>
                        <<<blocks, 256, 0, s_comp>>>(fb_tmp, nxt, key.rows, key.width, dt_f, 8, d_band_hot);
                    std::swap(cur, nxt);
                }
                for (int g = 0; g < n24; ++g) {
                    fast_stencil_sweep_kernel<8, 4, 16, SweepMode::Grouped24, false>
                        <<<blocks, 512, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, 8, d_band_hot);
                    fast_stencil_sweep_kernel<8, 8, 8, SweepMode::Fallback, false>
                        <<<blocks, 256, 0, s_comp>>>(cur, fb_tmp, key.rows, key.width, dt_f, 8, d_band_hot);
                    fast_stencil_sweep_kernel<8, 8, 8, SweepMode::Fallback, false>
                        <<<blocks, 256, 0, s_comp>>>(fb_tmp, cur, key.rows, key.width, dt_f, 8, d_band_hot);
                    fast_stencil_sweep_kernel<8, 8, 8, SweepMode::Fallback, false>
                        <<<blocks, 256, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, 8, d_band_hot);
                    std::swap(cur, nxt);
                }
            }
        }
        if (cudaStreamEndCapture(s_comp, &graph) != cudaSuccess || !graph) return nullptr;
        cudaGraphExec_t exec = nullptr;
        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
            cudaGraphDestroy(graph);
            return nullptr;
        }
        cudaGraphDestroy(graph);
        BandGraphEntry e;
        e.key = key;
        e.exec = exec;
        e.final_in_out = (cur == static_cast<float*>(key.out_ptr));
        graphs.push_back(e);
        return &graphs.back();
    }

    // Submits all H2D/compute/D2H ops without blocking on D2H or CPU c20 decode.
    // Returns: 0 = submitted (caller MUST call run_bands_finish outside team_run),
    //          1 = triplet overflow (retry with want_triplets=false),
    //          2 = hard overflow/error (streams synced cleanly; fallback to v11).
    template <class FinishAttn, class CheckBg>
    int run_bands_submit(
        const double* host_grid,
        bool want_triplets,
        UploadPacker* packer,
        size_t& uploaded_io,
        const double* d_energy,
        const int64_t* d_coords,
        int N,
        cudaEvent_t ev_attn_done,
        bool scatter_deposits,
        double* out_grid,
        int H,
        int W,
        int steps,
        double dt,
        bool out_pinned,
        bool background,
        const HotSites* sites,
        const int* d_ext_invalid,
        int* h_ext_invalid,
        FinishAttn&& finish_attention,
        bool call_finish_if_not_bg,
        CheckBg&& check_bg_fn,
        BandRunPlan& plan,
        bool* out_attn_refined = nullptr) {
        plan = BandRunPlan{};
        plan.prof_sf = (std::getenv("LF_PROF_SF") != nullptr);
        plan.t_r0 = plan.prof_sf ? now_ms() : 0.0;
        if (plan.prof_sf) {
            cudaEventCreate(&plan.pe0);
            cudaEventCreate(&plan.pe1);
            cudaEventCreate(&plan.pe2);
            cudaEventCreate(&plan.pe3);
        }
        auto cleanup_ev = [&]() {
            if (plan.prof_sf) {
                if (plan.pe0) cudaEventDestroy(plan.pe0);
                if (plan.pe1) cudaEventDestroy(plan.pe1);
                if (plan.pe2) cudaEventDestroy(plan.pe2);
                if (plan.pe3) cudaEventDestroy(plan.pe3);
                plan.pe0 = plan.pe1 = plan.pe2 = plan.pe3 = nullptr;
            }
        };

        choose_band_layout(H, W, steps, dt, out_pinned, background, plan);
        const int bands = plan.bands;
        const int padding = plan.padding;
        const size_t cells = plan.cells;
        const bool direct_d2h = plan.direct_d2h;
        plan.want_triplets = want_triplets;
        plan.has_sites = (background && sites && sites->count > 0);
        if (plan.has_sites) plan.sites = *sites;
        plan.has_ext_invalid = (d_ext_invalid != nullptr && h_ext_invalid != nullptr);
        plan.h_ext_invalid = h_ext_invalid;

        if (!ensure_packed_in(H, W)) { cleanup_ev(); return 2; }
        const size_t trip_cells = want_triplets ? ((cells / 48) * 48) : 0;
        const int pitch = sweep_stride(W);

        int max_band_rows = 0;
        for (int b = 0; b < bands; ++b) {
            int br = (plan.edges[b + 1] - plan.edges[b]) + 2 * padding;
            if (br > max_band_rows) max_band_rows = br;
        }
        const size_t band_floats = static_cast<size_t>(max_band_rows) * pitch;
        if (band_floats > d_buf_cap || band_floats > d_fb_cap) {
            if (cudaStreamSynchronize(s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
            if (cudaStreamSynchronize(s_dn) != cudaSuccess) { cleanup_ev(); return 2; }
            if (!ensure_dev(d_buf0, d_buf_cap, band_floats)) { cleanup_ev(); return 2; }
            size_t ncap = std::max(band_floats, d_fb_cap + d_fb_cap / 2);
            if (d_buf1) cudaFree(d_buf1);
            if (d_buf_fb) cudaFree(d_buf_fb);
            if (cudaMalloc(&d_buf1, ncap * sizeof(float)) != cudaSuccess) { d_buf1 = nullptr; d_buf_fb = nullptr; d_fb_cap = 0; cleanup_ev(); return 2; }
            if (cudaMalloc(&d_buf_fb, ncap * sizeof(float)) != cudaSuccess) { cudaFree(d_buf1); d_buf1 = nullptr; d_buf_fb = nullptr; d_fb_cap = 0; cleanup_ev(); return 2; }
            d_fb_cap = ncap;
            graphs.clear();
        }

        if (direct_d2h) {
            if (!ensure_dev(d_out_f64, d_out_f64_cap, cells)) { cleanup_ev(); return 2; }
        } else {
            size_t c20_max = ((cells + lf20::GROUP - 1) / lf20::GROUP) * lf20::BYTES_PER_GROUP + 64;
            if (!ensure_dev(d_out_c20, d_out_c20_cap, c20_max)) { cleanup_ev(); return 2; }
            if (!ensure_pinned(h_dn_stage, h_dn_cap, c20_max)) { cleanup_ev(); return 2; }
        }

        if (plan.has_sites) {
            size_t pneed = static_cast<size_t>(sites->count) * PATCH_SIZE;
            if (!ensure_dev(d_patch0, d_patch_cap, pneed * 2)) { cleanup_ev(); return 2; }
            d_patch1 = d_patch0 + pneed;
            if (!ensure_pinned(h_sites_stage, h_sites_cap, static_cast<size_t>(sites->count) * PATCH_INNER_SIZE)) { cleanup_ev(); return 2; }
        }

        if (cudaMemsetAsync(d_ovf, 0, sizeof(int), s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
        if (!direct_d2h && cudaMemsetAsync(d_c20_cnt, 0, sizeof(uint32_t), s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
        if (plan.prof_sf) cudaEventRecord(plan.pe0, s_comp);

        bool attn_waited = false;
        int sample_band = bands - 1;
        size_t c20_cur = 0;
        bool bg_fin_called = false;

        if (!background && call_finish_if_not_bg) {
            finish_attention();
            if (out_attn_refined) *out_attn_refined = true;
        }

        for (int b = 0; b < bands; ++b) {
            const int r0 = plan.edges[b];
            const int owned = plan.edges[b + 1] - r0;
            const int brows = owned + 2 * padding;
            const size_t finish = std::min(cells, static_cast<size_t>(r0 + brows) * W);

            int urc = upload_until(host_grid, cells, uploaded_io, finish, want_triplets, packer);
            if (urc != 0) {
                cudaStreamSynchronize(s_up);
                cudaStreamSynchronize(s_comp);
                cudaStreamSynchronize(s_dn);
                if (!background && scatter_deposits && attn_waited) {
                    int sb = std::min(256, std::max(1, (N + 255) / 256));
                    clear_deposits_f64_kernel<<<sb, 256, 0, s_comp>>>(d_coords, d_deposits, N, W);
                    cudaStreamSynchronize(s_comp);
                }
                cleanup_ev();
                return (urc == 1 && want_triplets) ? 1 : 2;
            }
            if (cudaEventRecord(ev_band_up, s_up) != cudaSuccess) { cleanup_ev(); return 2; }
            if (cudaStreamWaitEvent(s_comp, ev_band_up, 0) != cudaSuccess) { cleanup_ev(); return 2; }
            if (b == 0 && plan.prof_sf) cudaEventRecord(plan.pe1, s_comp);

            if (b == bands - 1) {
                check_bg_fn(s_comp, d_packed_in, trip_cells, want_triplets);
            }

            if (!background && !attn_waited) {
                if (ev_attn_done && cudaStreamWaitEvent(s_comp, ev_attn_done, 0) != cudaSuccess) { cleanup_ev(); return 2; }
                if (scatter_deposits) {
                    int sb = std::min(256, std::max(1, (N + 255) / 256));
                    scatter_deposits_f64_kernel<<<sb, 256, 0, s_comp>>>(d_energy, d_coords, d_deposits, N, W);
                }
                attn_waited = true;
            }

            if (plan.has_sites && b == bands - 1) {
                if (!bg_fin_called) {
                    finish_attention();
                    bg_fin_called = true;
                    if (out_attn_refined) *out_attn_refined = true;
                }
                if (ev_attn_done && cudaStreamWaitEvent(s_up, ev_attn_done, 0) != cudaSuccess) { cleanup_ev(); return 2; }
                const int plen = sites->count * PATCH_SIZE;
                local_seeds_kernel<<<(plen + 255) / 256, 256, 0, s_up>>>(
                    d_packed_in, d_deposits, d_patch0, H, W, *sites, trip_cells, want_triplets, d_ovf);
                float* pcur = d_patch0;
                float* pnxt = d_patch1;
                dim3 pblk(1, sites->count * 2);
                const float dt_f = static_cast<float>(dt);
                for (int left = steps; left > 0; left -= SWEEP_ROUNDS) {
                    int cnt = std::min(left, SWEEP_ROUNDS);
                    fast_stencil_sweep_kernel<SWEEP_ROUNDS, SWEEP_SPAN, SWEEP_GROUPS, SweepMode::Regular, false, true>
                        <<<pblk, 256, 0, s_up>>>(pcur, pnxt, sites->count * PATCH_H, PATCH_W, dt_f, cnt, nullptr);
                    std::swap(pcur, pnxt);
                }
                const int ilen = sites->count * PATCH_INNER_SIZE;
                gather_sites_kernel<<<(ilen + 255) / 256, 256, 0, s_up>>>(pcur, pnxt, sites->count);
                if (cudaEventRecord(ev_sites_done, s_up) != cudaSuccess) { cleanup_ev(); return 2; }
                d_patch1 = pnxt;
            }

            dim3 sblks((W + 255) / 256, std::min(brows, 65535));
            seed_band_kernel<<<sblks, 256, 0, s_comp>>>(
                d_packed_in, background ? nullptr : d_deposits, d_buf0,
                H, W, pitch, r0, brows, trip_cells, want_triplets, d_ovf);

            BandGraphKey key{d_buf0, d_buf1, d_buf_fb, brows, W, pitch, steps, dt, background, bands == 1};
            const BandGraphEntry* ge = get_graph(key);
            if (!ge) {
                cudaStreamSynchronize(s_comp);
                cudaStreamSynchronize(s_dn);
                cudaStreamSynchronize(s_up);
                if (!background && scatter_deposits) {
                    int sb = std::min(256, std::max(1, (N + 255) / 256));
                    clear_deposits_f64_kernel<<<sb, 256, 0, s_comp>>>(d_coords, d_deposits, N, W);
                    cudaStreamSynchronize(s_comp);
                }
                cleanup_ev();
                return 2;
            }
            if (cudaGraphLaunch(ge->exec, s_comp) != cudaSuccess) { cleanup_ev(); return 2; }

            const float* final_ptr = (ge->final_in_out ? d_buf1 : d_buf0) + static_cast<size_t>(padding) * pitch;
            const size_t out_elems = static_cast<size_t>(owned) * W;
            const size_t dest = (static_cast<size_t>(r0 + padding) * W) % cells;
            const size_t first = std::min(out_elems, cells - dest);

            if (direct_d2h) {
                double* d_dst = d_out_f64 + static_cast<size_t>(r0) * W;
                dim3 oblks((((W + 3) >> 2) + 255) / 256, std::min(owned, 65535));
                output_band_f64_kernel<<<oblks, 256, 0, s_comp>>>(final_ptr, d_dst, owned, W, pitch);
                if (cudaEventRecord(ev_band_done[b], s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
                if (cudaStreamWaitEvent(s_dn, ev_band_done[b], 0) != cudaSuccess) { cleanup_ev(); return 2; }
                bool measure = (b == sample_band && d2h_gbps < 8.0 && out_elems * 8 >= (384 << 10));
                if (measure) cudaEventRecord(ev_bw0, s_dn);
                if (cudaMemcpyAsync(out_grid + dest, d_dst, first * sizeof(double),
                                    cudaMemcpyDeviceToHost, s_dn) != cudaSuccess) { cleanup_ev(); return 2; }
                if (first < out_elems) {
                    if (cudaMemcpyAsync(out_grid, d_dst + first, (out_elems - first) * sizeof(double),
                                        cudaMemcpyDeviceToHost, s_dn) != cudaSuccess) { cleanup_ev(); return 2; }
                }
                if (measure) { cudaEventRecord(ev_bw1, s_dn); plan.sample_bytes = out_elems * 8; }
            } else {
                const size_t ng = (out_elems + lf20::GROUP - 1) / lf20::GROUP;
                const size_t nbytes = ng * lf20::BYTES_PER_GROUP;
                plan.c20_off[b] = c20_cur;
                c20_cur += nbytes;
                int cblks = std::min(1024, std::max(1, static_cast<int>((ng + 255) / 256)));
                output_band_c20_kernel<<<cblks, 256, 0, s_comp>>>(
                    final_ptr, d_out_c20 + plan.c20_off[b], owned, W, pitch,
                    static_cast<uint32_t>(dest), static_cast<uint32_t>(cells),
                    d_c20_cnt, d_c20_idx, d_c20_val, d_ovf);
                if (cudaEventRecord(ev_band_done[b], s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
                if (cudaStreamWaitEvent(s_dn, ev_band_done[b], 0) != cudaSuccess) { cleanup_ev(); return 2; }
                bool measure = (b == sample_band && d2h_gbps < 8.0 && nbytes >= (384 << 10));
                if (measure) cudaEventRecord(ev_bw0, s_dn);
                if (cudaMemcpyAsync(h_dn_stage + plan.c20_off[b], d_out_c20 + plan.c20_off[b],
                                    nbytes, cudaMemcpyDeviceToHost, s_dn) != cudaSuccess) { cleanup_ev(); return 2; }
                if (measure) { cudaEventRecord(ev_bw1, s_dn); plan.sample_bytes = nbytes; }
            }
            if (cudaEventRecord(ev_dn_done[b], s_dn) != cudaSuccess) { cleanup_ev(); return 2; }

            if (background && !bg_fin_called && b == 1) {
                finish_attention();
                bg_fin_called = true;
                if (out_attn_refined) *out_attn_refined = true;
            }
        }
        if (background && !bg_fin_called) {
            finish_attention();
            if (out_attn_refined) *out_attn_refined = true;
        }

        if (plan.prof_sf) { cudaEventRecord(plan.pe2, s_comp); cudaEventRecord(plan.pe3, s_dn); }

        if (plan.has_sites) {
            if (cudaStreamWaitEvent(s_dn, ev_sites_done, 0) != cudaSuccess) { cleanup_ev(); return 2; }
            if (cudaMemcpyAsync(h_sites_stage, d_patch1,
                                static_cast<size_t>(sites->count) * PATCH_INNER_SIZE * sizeof(float),
                                cudaMemcpyDeviceToHost, s_dn) != cudaSuccess) { cleanup_ev(); return 2; }
        }
        if (scatter_deposits || plan.has_sites || !background) {
            int sb = std::min(256, std::max(1, (N + 255) / 256));
            if (plan.has_sites) cudaStreamWaitEvent(s_comp, ev_sites_done, 0);
            if (N > 0) clear_deposits_f64_kernel<<<sb, 256, 0, s_comp>>>(d_coords, d_deposits, N, W);
        }
        if (!direct_d2h) {
            if (cudaMemcpyAsync(h_c20_cnt, d_c20_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
            if (cudaMemcpyAsync(h_c20_idx, d_c20_idx, C20_OVF_CAP * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
            if (cudaMemcpyAsync(h_c20_val, d_c20_val, C20_OVF_CAP * sizeof(float), cudaMemcpyDeviceToHost, s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
        }
        if (cudaMemcpyAsync(h_ovf, d_ovf, sizeof(int), cudaMemcpyDeviceToHost, s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
        if (plan.has_ext_invalid) {
            if (cudaMemcpyAsync(h_ext_invalid, d_ext_invalid, sizeof(int), cudaMemcpyDeviceToHost, s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
        }
        return 0;
    }

    // MUST be called OUTSIDE team_run so host_c20_to_f64 uses full 4-thread OpenMP.
    bool run_bands_finish(BandRunPlan& plan, double* out_grid) {
        auto cleanup_ev = [&]() {
            if (plan.prof_sf) {
                if (plan.pe0) cudaEventDestroy(plan.pe0);
                if (plan.pe1) cudaEventDestroy(plan.pe1);
                if (plan.pe2) cudaEventDestroy(plan.pe2);
                if (plan.pe3) cudaEventDestroy(plan.pe3);
                plan.pe0 = plan.pe1 = plan.pe2 = plan.pe3 = nullptr;
            }
        };
        double t_dec0 = plan.prof_sf ? now_ms() : 0.0;
        if (!plan.direct_d2h) {
            for (int b = 0; b < plan.bands; ++b) {
                if (cudaEventSynchronize(ev_dn_done[b]) != cudaSuccess) { cleanup_ev(); return false; }
                const int r0 = plan.edges[b];
                const int owned = plan.edges[b + 1] - r0;
                const size_t out_elems = static_cast<size_t>(owned) * plan.W;
                const size_t dest = (static_cast<size_t>(r0 + plan.padding) * plan.W) % plan.cells;
                const size_t first = std::min(out_elems, plan.cells - dest);
                if (first == out_elems) {
                    host_c20_to_f64(h_dn_stage + plan.c20_off[b], out_grid + dest, out_elems, plan.cells >= 524288);
                } else {
                    if (h_wrap_tmp.size() < out_elems) h_wrap_tmp.resize(out_elems);
                    host_c20_to_f64(h_dn_stage + plan.c20_off[b], h_wrap_tmp.data(), out_elems, false);
                    std::memcpy(out_grid + dest, h_wrap_tmp.data(), first * sizeof(double));
                    std::memcpy(out_grid, h_wrap_tmp.data() + first, (out_elems - first) * sizeof(double));
                }
            }
        }
        double t_dec1 = plan.prof_sf ? now_ms() : 0.0;
        if (cudaStreamSynchronize(s_dn) != cudaSuccess) { cleanup_ev(); return false; }
        if (cudaStreamSynchronize(s_comp) != cudaSuccess) { cleanup_ev(); return false; }

        if (plan.sample_bytes > 0) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, ev_bw0, ev_bw1) == cudaSuccess && ms > 0.0f) {
                d2h_gbps = std::max(d2h_gbps, static_cast<double>(plan.sample_bytes) / (ms * 1.0e6));
            }
        }
        if (plan.prof_sf) {
            float ms_wait = 0, ms_comp = 0, ms_dn = 0;
            cudaEventElapsedTime(&ms_wait, plan.pe0, plan.pe1);
            cudaEventElapsedTime(&ms_comp, plan.pe1, plan.pe2);
            cudaEventElapsedTime(&ms_dn, plan.pe1, plan.pe3);
            int last_hot = 0;
            cudaMemcpy(&last_hot, d_band_hot, sizeof(int), cudaMemcpyDeviceToHost);
            std::fprintf(stderr, "[SF] %dx%d T=%d bg=%d bands=%d trip=%d direct=%d gbps=%.2f last_hot=%d ovf=%d | wait=%.2f comp=%.2f dn=%.2f dec=%.2f tot_rb=%.2f\n",
                         plan.H, plan.W, plan.steps, plan.background?1:0, plan.bands, plan.want_triplets?1:0, plan.direct_d2h?1:0, d2h_gbps, last_hot, *h_ovf, ms_wait, ms_comp, ms_dn, t_dec1-t_dec0, now_ms()-plan.t_r0);
        }
        cleanup_ev();

        if (*h_ovf != 0 || (plan.has_ext_invalid && *plan.h_ext_invalid != 0)) {
            return false;
        }
        if (!plan.direct_d2h) {
            uint32_t cnt = std::min(*h_c20_cnt, C20_OVF_CAP);
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t idx = h_c20_idx[i];
                if (idx < plan.cells) out_grid[idx] = static_cast<double>(h_c20_val[i]);
            }
        }
        if (plan.has_sites) {
            overlay_sites_cpu(out_grid, h_sites_stage, plan.sites, plan.H, plan.W);
        }
        return true;
    }
};

} // namespace sf
