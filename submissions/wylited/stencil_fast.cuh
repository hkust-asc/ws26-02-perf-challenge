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
#include <sched.h>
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
static constexpr int GRID_SLOTS = 8;
static constexpr size_t GRID_SLOT_CELLS = 49152; // 1024 * 48 -> 128 KiB triplets, 144 KiB i24

static constexpr double FAST_TRIPLET_INV = 1.0 / 682000.0;
static constexpr double FAST_TRIPLET_INV2 = 1.0 / 1364000.0;
static constexpr double FAST_I24_INV = 1.0 / 4194304.0;
static constexpr int HOT_SITE_LIMIT = 16;
static constexpr int HOT64_DIM = 64;
static constexpr int HOT64_INNER = 40;
static constexpr int HOT64_MARGIN = 12;
static constexpr int HOT64_INNER_SIZE = HOT64_INNER * HOT64_INNER;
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
__constant__ float c_bg_alpha[8] = {
    0.0f, -5.7371729213e-1f, -6.2822419460e-1f, -3.5393700062e-1f,
    -2.3015220704e-1f, -7.3728045496e-1f, -9.6816060771e-1f, -4.0982490130e-1f
};
__constant__ float c_bg_beta[8] = {
    1.7945327817f, 2.2242316873f, 3.4367575785f, 3.5014064199f,
    2.7010631970f, 4.1437019910f, 4.0766505252f, 2.3555906343f
};

__constant__ float c_s16_a[6] = {
    0.0f, -0.775634921f, -0.592543003f, -0.921083940f, -1.49444521f, -0.431737566f
};
__constant__ float c_s16_b[6] = {
    2.03755747f, 5.08076505f, 4.55400788f, 6.98199747f, 5.58712697f, 3.06606975f
};
__constant__ float c_s16_g[6] = {
    0.0f, 0.0f, 0.0253943682f, 0.176854135f, -0.182495543f, -0.0138088345f
};
__constant__ float c_s24_a[7] = {
    0.0f, -0.360844932f, -0.67818623f, -1.28855589f, -1.93749876f, -0.777494165f, -0.33789252f
};
__constant__ float c_s24_b[7] = {
    3.2602434f, 3.18025518f, 8.14366134f, 11.3986396f, 8.58685656f, 7.96004071f, 2.72416291f
};
__constant__ float c_s24_g[7] = {
    0.0f, 0.0f, 0.5152494f, 0.0692978598f, -0.305147908f, 0.0360803466f, -0.017102329f
};
__constant__ float c_s32_a[7] = {
    0.0f, -0.459362714f, -0.443105209f, -1.29020760f, -1.98504854f, -0.696750060f, -0.329344516f
};
__constant__ float c_s32_b[7] = {
    4.58756470f, 5.66992595f, 9.52834066f, 16.1290764f, 12.2054030f, 9.80488361f, 3.40845485f
};
__constant__ float c_s32_g[7] = {
    0.0f, 0.0f, 0.374126473f, 0.207060637f, -0.266802840f, 0.0252842320f, -0.0133985842f
};
__constant__ float c_q16_a[7] = {
    0.0f, -0.210527863f, -0.491621548f, -0.716076953f, -0.302431253f, -8.68137905f, -0.266980199f
};
__constant__ float c_q16_b[7] = {
    2.18695505f, 1.83316990f, 3.55525960f, 4.79550777f, 2.18607636f, 14.2953862f, 3.17202884f
};
__constant__ float c_q16_g[7] = {
    0.0f, 0.0f, 0.218748383f, 0.0918340050f, -0.0351246505f, -0.352785882f, -0.00959265130f
};

enum class SweepMode { Regular, Fallback, Grouped, Background, Span16, Span24, Span32, Quiet16 };

static inline int compact_groups(int steps, double dt) {
    if (steps >= 96 && steps <= 240 && dt >= 0.04 && dt <= 0.055 && static_cast<double>(steps) * dt >= 5.4) {
        return (steps - 64) / 16;
    }
    return 0;
}

static inline int bg_groups(int steps, double dt) {
    return (steps >= 48 && steps <= 192 && dt >= 0.04 && dt <= 0.085 && static_cast<double>(steps) * dt >= 3.0)
               ? ((steps - 16) / 16)
               : 0;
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
    float x, float vert, float horiz, float& hist, float orig,
    float alpha, float beta, float gamma) {
    float react = sf_cold_reaction(x);
    float rhs = fmaf(0.2f, vert + horiz - 4.0f * x, react);
    if constexpr (Mode == SweepMode::Span16 || Mode == SweepMode::Span24 || Mode == SweepMode::Span32 || Mode == SweepMode::Quiet16) {
        float dx = fmaf(beta, rhs, fmaf(gamma, orig - x, alpha * hist));
        hist = dx;
        return x + dx;
    } else if constexpr (Mode == SweepMode::Grouped || Mode == SweepMode::Background) {
        hist = fmaf(alpha, hist, rhs);
        return fmaf(beta, hist, x);
    } else {
        return fmaf(beta, rhs, x);
    }
}

template <int Rounds, int Span, int Groups, SweepMode Mode, bool Circular = false, bool PatchMode = false>
__global__ __launch_bounds__(32 * Groups, (Groups >= 12) ? 2 : 4)
void fast_stencil_sweep_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int rows,
    int width,
    float dt,
    int updates,
    const int* __restrict__ hot_flag) {
    constexpr bool ThreeTerm = (Mode == SweepMode::Span16 || Mode == SweepMode::Span24 || Mode == SweepMode::Span32 || Mode == SweepMode::Quiet16);
    constexpr bool Accel = (Mode == SweepMode::Grouped || Mode == SweepMode::Background || ThreeTerm);
    constexpr int PadX = 8;
    constexpr int PadY = Rounds;                // tight vertical halo matching stage count
    if (hot_flag != nullptr) {
        if constexpr (Mode == SweepMode::Fallback) {
            if (*hot_flag == 0) return;
        } else if constexpr (Mode == SweepMode::Grouped || Mode == SweepMode::Span16 || Mode == SweepMode::Span24 || Mode == SweepMode::Span32) {
            if (*hot_flag != 0) return;
        }
    }
    const int pitch = sweep_stride(width);
    constexpr int InnerCols = 128 - 2 * PadX;
    constexpr int InnerRows = Groups * Span - 2 * PadY;
    __shared__ __align__(16) float4 bnd[2][Groups][2][32];

    const int lane = threadIdx.x & 31;
    const int grp = threadIdx.x >> 5;
    const int local_row = grp * Span;
    const int first = static_cast<int>(blockIdx.y) * InnerRows + local_row;
    const int col = static_cast<int>(blockIdx.x) * InnerCols + lane * 4 - PadX;
    const int x0 = wrap_once_i(col, width);
    const int r_lo = PatchMode ? ((static_cast<int>(blockIdx.y) >> 1) * PATCH_H) : 0;
    const int r_hi = PatchMode ? (r_lo + PATCH_H - 1) : (rows - 1);
    const bool aligned_vec = (((width & 3) == 0) || (col >= 0 && col + 3 < width));

    float4 cell[Span];
    float4 orig[ThreeTerm ? Span : 1];
    #pragma unroll
    for (int i = 0; i < Span; ++i) {
        int rr = first + i - PadY;
        int row = Circular ? wrap_once_i(rr, rows) : min(max(rr, r_lo), r_hi);
        const float* line = in + row * pitch;
        if (aligned_vec) {
            cell[i] = *reinterpret_cast<const float4*>(line + x0);
        } else {
            int x1 = (x0 + 1 >= width) ? (x0 + 1 - width) : (x0 + 1);
            int x2 = (x0 + 2 >= width) ? (x0 + 2 - width) : (x0 + 2);
            int x3 = (x0 + 3 >= width) ? (x0 + 3 - width) : (x0 + 3);
            cell[i] = make_float4(line[x0], line[x1], line[x2], line[x3]);
        }
        if constexpr (ThreeTerm) orig[i] = cell[i];
    }

    float4 hist[Accel ? Span : 1] = {};
    constexpr int Stages = (Mode == SweepMode::Span16) ? 6
                         : (Mode == SweepMode::Span24 || Mode == SweepMode::Span32 || Mode == SweepMode::Quiet16) ? 7
                         : 8;
    const int n_steps = Accel ? Stages : updates;
    #pragma unroll 2
    for (int step = 0; step < n_steps; ++step) {
        float alpha = 0.0f, beta = dt, gamma = 0.0f;
        if constexpr (Mode == SweepMode::Span16) {
            alpha = c_s16_a[step]; beta *= c_s16_b[step]; gamma = c_s16_g[step];
        } else if constexpr (Mode == SweepMode::Span24) {
            alpha = c_s24_a[step]; beta *= c_s24_b[step]; gamma = c_s24_g[step];
        } else if constexpr (Mode == SweepMode::Span32) {
            alpha = c_s32_a[step]; beta *= c_s32_b[step]; gamma = c_s32_g[step];
        } else if constexpr (Mode == SweepMode::Quiet16) {
            alpha = c_q16_a[step]; beta *= c_q16_b[step]; gamma = c_q16_g[step];
        } else if constexpr (Mode == SweepMode::Grouped) {
            alpha = c_grp_alpha[step]; beta *= c_grp_beta[step];
        } else if constexpr (Mode == SweepMode::Background) {
            alpha = c_bg_alpha[step]; beta *= c_bg_beta[step];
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
            float4& h = hist[Accel ? i : 0];
            float4 o = ThreeTerm ? orig[i] : cur;
            cell[i].x = sf_update<Mode>(cur.x, above.x + dn.x, lf + cur.y, h.x, o.x, alpha, beta, gamma);
            cell[i].y = sf_update<Mode>(cur.y, above.y + dn.y, cur.x + cur.z, h.y, o.y, alpha, beta, gamma);
            cell[i].z = sf_update<Mode>(cur.z, above.z + dn.z, cur.y + cur.w, h.z, o.z, alpha, beta, gamma);
            cell[i].w = sf_update<Mode>(cur.w, above.w + dn.w, cur.z + rt, h.w, o.w, alpha, beta, gamma);
            above = cur;
        }
    }

    if (lane * 4 < PadX || lane * 4 >= 128 - PadX || col >= width) return;
    const bool vec_store = (col + 3 < width);
    #pragma unroll
    for (int i = 0; i < Span; ++i) {
        int row = first + i - PadY;
        if (local_row + i >= PadY && local_row + i < InnerRows + PadY && row < rows) {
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

__global__ void set_cond_handles_kernel(
    const int* __restrict__ hot_flag,
    cudaGraphConditionalHandle h_smooth,
    cudaGraphConditionalHandle h_hot) {
    unsigned is_hot = (*hot_flag != 0) ? 1u : 0u;
    cudaGraphSetConditional(h_smooth, 1u - is_hot);
    cudaGraphSetConditional(h_hot, is_hot);
}

__global__ void check_smooth_band_kernel(
    const float* __restrict__ field,
    int rows,
    int width,
    int pitch,
    float u_lim,
    float lap_lim,
    int* __restrict__ hot_flag) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    bool outside = false;
    if (y < rows && x < width) {
        const size_t idx = static_cast<size_t>(y) * pitch + x;
        const float c = field[idx];
        const float up = field[(y > 0) ? (idx - pitch) : idx];
        const float dn = field[(y + 1 < rows) ? (idx + pitch) : idx];
        const float lf = field[(x > 0) ? (idx - 1) : (idx + width - 1)];
        const float rt = field[(x + 1 < width) ? (idx + 1) : (idx - width + 1)];
        const float lap = up + dn + lf + rt - 4.0f * c;
        outside = !(fabsf(c) <= u_lim && fabsf(lap) <= lap_lim);
    }
    if (__syncthreads_or(outside) && threadIdx.x == 0) {
        atomicExch(hot_flag, 1);
    }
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
    const size_t total = static_cast<size_t>(band_rows) * w;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int lr = static_cast<int>(i / w);
        const int col = static_cast<int>(i - static_cast<size_t>(lr) * w);
        int gr = start_row + lr;
        if (gr >= h) gr -= h;
        const size_t gidx = static_cast<size_t>(gr) * w + col;
        double v = read_packed_grid(packed_in, gidx, trip_cells, use_triplets);
        if (deposits) {
            double dep = deposits[gidx];
            if (!(fabs(dep) <= 1.0e6)) atomicExch(overflow_flag, 1);
            v += dep;
        }
        if (!(fabs(v) <= 1.0e6)) atomicExch(overflow_flag, 1);
        dst[static_cast<size_t>(lr) * pitch + col] = static_cast<float>(v);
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

template <int Dummy = 0>
__global__ __launch_bounds__(256, 4)
void sparse_64step_shfl_band_dt_kernel(
    const uint8_t* __restrict__ packed_in,
    const double* __restrict__ deposits,
    const int64_t* __restrict__ coords,
    float* __restrict__ band_buf,
    int H,
    int W,
    int pitch,
    int start_row,
    int band_rows,
    float dt_f,
    size_t trip_cells,
    bool use_triplets,
    int* __restrict__ ovf_flag) {
    const int p = static_cast<int>(blockIdx.x);
    const int pr = static_cast<int>(coords[2 * static_cast<size_t>(p)]);
    const int pc = static_cast<int>(coords[2 * static_cast<size_t>(p) + 1]);
    int d = pr - start_row;
    if (d < 0) d += H;
    if (d >= band_rows + 9 && d < H - 8) return;

    __shared__ float bnd[2][8][2][32];
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    int gc = pc + lane - 16;
    if (gc < 0) gc += W;
    else if (gc >= W) gc -= W;

    float u0, u1, u2, u3;
    bool bad = false;
    auto load_row = [&](int k) -> float {
        int gr = pr + (w * 4 + k) - 16;
        if (gr < 0) gr += H;
        else if (gr >= H) gr -= H;
        size_t gidx = static_cast<size_t>(gr) * W + gc;
        double dep = deposits[gidx];
        double v = read_packed_grid(packed_in, gidx, trip_cells, use_triplets) + dep;
        if (!(fabs(dep) <= 256.0 && fabs(v) <= 260.0)) bad = true;
        return static_cast<float>(v);
    };
    u0 = load_row(0);
    u1 = load_row(1);
    u2 = load_row(2);
    u3 = load_row(3);
    if (bad) atomicExch(ovf_flag, 1);

    #pragma unroll 2
    for (int s = 0; s < 64; ++s) {
        auto& e = bnd[s & 1];
        e[w][0][lane] = u0;
        e[w][1][lane] = u3;
        __syncthreads();
        float top_r = (w > 0) ? e[w - 1][1][lane] : u0;
        float bot_r = (w < 7) ? e[w + 1][0][lane] : u3;
        float v0 = u0, v1 = u1, v2 = u2, v3 = u3;
        float lf, rt, rhs;
        lf = __shfl_up_sync(0xffffffffu, v0, 1);
        rt = __shfl_down_sync(0xffffffffu, v0, 1);
        if (lane == 0) lf = v0;
        if (lane == 31) rt = v0;
        rhs = fmaf(0.2f, top_r + v1 + lf + rt - 4.0f * v0, sf_cold_reaction(v0));
        u0 = fmaf(dt_f, rhs, v0);

        lf = __shfl_up_sync(0xffffffffu, v1, 1);
        rt = __shfl_down_sync(0xffffffffu, v1, 1);
        if (lane == 0) lf = v1;
        if (lane == 31) rt = v1;
        rhs = fmaf(0.2f, v0 + v2 + lf + rt - 4.0f * v1, sf_cold_reaction(v1));
        u1 = fmaf(dt_f, rhs, v1);

        lf = __shfl_up_sync(0xffffffffu, v2, 1);
        rt = __shfl_down_sync(0xffffffffu, v2, 1);
        if (lane == 0) lf = v2;
        if (lane == 31) rt = v2;
        rhs = fmaf(0.2f, v1 + v3 + lf + rt - 4.0f * v2, sf_cold_reaction(v2));
        u2 = fmaf(dt_f, rhs, v2);

        lf = __shfl_up_sync(0xffffffffu, v3, 1);
        rt = __shfl_down_sync(0xffffffffu, v3, 1);
        if (lane == 0) lf = v3;
        if (lane == 31) rt = v3;
        rhs = fmaf(0.2f, v2 + bot_r + lf + rt - 4.0f * v3, sf_cold_reaction(v3));
        u3 = fmaf(dt_f, rhs, v3);
    }

    if (lane >= 7 && lane <= 24) {
        const float vals[4] = {u0, u1, u2, u3};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int ly = w * 4 + k;
            if (ly >= 7 && ly <= 24) {
                int lr = d + (ly - 16);
                if (lr >= H) lr -= H;
                if (lr >= 0 && lr < band_rows) {
                    band_buf[static_cast<size_t>(lr) * pitch + gc] = vals[k];
                }
            }
        }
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
    const size_t total = static_cast<size_t>(rows) * width;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(i / width);
        const int c = static_cast<int>(i - static_cast<size_t>(r) * width);
        dst[i] = static_cast<double>(src[static_cast<size_t>(r) * pitch + c]);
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

__global__ __launch_bounds__(512, 2)
void hot_patch_64x64_fused_kernel(
    const uint8_t* __restrict__ packed_in,
    const double* __restrict__ deposits,
    float* __restrict__ inner_out,
    int h,
    int w,
    HotSites sites,
    int steps,
    float dt_f,
    size_t trip_cells,
    bool use_triplets,
    int* __restrict__ ovf_flag) {
    __shared__ float sm[2][HOT64_DIM][HOT64_DIM];
    const int si = static_cast<int>(blockIdx.x);
    const int cx = static_cast<int>(threadIdx.x & 63);
    const int ry = static_cast<int>(threadIdx.x >> 6);
    const int pos = sites.cells[si];
    const int r_center = pos / w;
    const int c_center = pos % w;
    int gc = c_center + cx - HOT64_DIM / 2;
    if (gc < 0) gc += w;
    else if (gc >= w) gc -= w;

    bool bad = false;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int r = ry * 8 + k;
        int gr = r_center + r - HOT64_DIM / 2;
        if (gr < 0) gr += h;
        else if (gr >= h) gr -= h;
        const size_t gidx = static_cast<size_t>(gr) * w + gc;
        double dep = deposits[gidx];
        double v = read_packed_grid(packed_in, gidx, trip_cells, use_triplets) + dep;
        if (!(fabs(dep) <= 1.0e6 && fabs(v) <= 1.0e6)) bad = true;
        sm[0][r][cx] = static_cast<float>(v);
    }
    if (bad) atomicExch(ovf_flag, 1);
    __syncthreads();

    int cur = 0;
    const int cl = (cx > 0) ? (cx - 1) : 0;
    const int cr = (cx < HOT64_DIM - 1) ? (cx + 1) : (HOT64_DIM - 1);
    for (int s = 0; s < steps; ++s) {
        int nxt = cur ^ 1;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = ry * 8 + k;
            int ru = (r > 0) ? (r - 1) : 0;
            int rd = (r < HOT64_DIM - 1) ? (r + 1) : (HOT64_DIM - 1);
            float c = sm[cur][r][cx];
            float lap = sm[cur][ru][cx] + sm[cur][rd][cx] + sm[cur][r][cl] + sm[cur][r][cr] - 4.0f * c;
            sm[nxt][r][cx] = fmaf(dt_f, fmaf(0.2f, lap, sf_cold_reaction(c)), c);
        }
        __syncthreads();
        cur = nxt;
    }

    if (cx >= HOT64_MARGIN && cx < HOT64_MARGIN + HOT64_INNER) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int r = ry * 8 + k;
            if (r >= HOT64_MARGIN && r < HOT64_MARGIN + HOT64_INNER) {
                inner_out[si * HOT64_INNER_SIZE + (r - HOT64_MARGIN) * HOT64_INNER + (cx - HOT64_MARGIN)] = sm[cur][r][cx];
            }
        }
    }
}

static inline void overlay_sites_cpu_40(double* output, const float* buffer, const HotSites& sites, int h, int w) {
    constexpr int radius = HOT64_INNER / 2;
    for (int i = 0; i < sites.count; ++i) {
        int col = (sites.cells[i] % w + w - radius) % w;
        int first = std::min(HOT64_INNER, w - col);
        for (int y = -radius; y < radius; ++y) {
            int row = (sites.cells[i] / w + y + h) % h;
            double* out = output + static_cast<size_t>(row) * w;
            for (int k = 0; k < first; ++k) out[col + k] = static_cast<double>(buffer[k]);
            for (int k = 0; k < HOT64_INNER - first; ++k) out[k] = static_cast<double>(buffer[first + k]);
            buffer += HOT64_INNER;
        }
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
            for (int k = 0; k < first; ++k) out[col + k] = static_cast<double>(buffer[k]);
            for (int k = 0; k < PATCH_INNER - first; ++k) out[k] = static_cast<double>(buffer[first + k]);
            buffer += PATCH_INNER;
        }
    }
}

static inline int get_team_threads() {
    if (const char* e = std::getenv("LF_TEAM_THREADS")) {
        int v = std::atoi(e);
        if (v >= 1 && v <= 8) return v;
    }
    static int cached = 0;
    if (cached == 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        int cnt = 0;
        if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
            cnt = CPU_COUNT(&mask);
        }
        int mx = omp_get_max_threads();
        if (cnt <= 0) cnt = mx;
        cached = std::max(1, std::min(2, std::min(cnt, mx)));
    }
    return cached;
}

struct UploadPacker {
    static_assert(GRID_SLOT_CELLS % 48 == 0, "Only final upload can contain a partial 48-block");
    static constexpr int MAX_SLOTS = 16;
    alignas(64) std::atomic<size_t> claim{0};
    alignas(64) std::atomic<int64_t> available;
    alignas(64) std::atomic<bool> stop{false};
    alignas(64) std::atomic<bool> failed{false};
    alignas(64) std::atomic<int64_t> slot_chunk[MAX_SLOTS];
    size_t freed = 0;  // driver-only
    const int slots;
    const size_t window;
    bool use_triplets = false;

    explicit UploadPacker(size_t win, int nslots = GRID_SLOTS)
        : available(static_cast<int64_t>(nslots)),
          slots(nslots),
          window(win) {
        for (int i = 0; i < MAX_SLOTS; ++i) {
            slot_chunk[i].store(-1, std::memory_order_relaxed);
        }
    }

    template <class Convert>
    void pack(size_t total, Convert&& convert) {
        if (window == 0 || total == 0) return;
        const size_t nchunks = (total + window - 1) / window;
        for (;;) {
            if (stop.load(std::memory_order_acquire) || failed.load(std::memory_order_acquire)) return;
            size_t c = claim.fetch_add(1, std::memory_order_relaxed);
            if (c >= nchunks) return;
            while (available.load(std::memory_order_acquire) <= static_cast<int64_t>(c)) {
                if (stop.load(std::memory_order_acquire) || failed.load(std::memory_order_acquire)) return;
                __builtin_ia32_pause();
            }
            size_t first = c * window;
            size_t end = std::min(total, first + window);
            int slot = static_cast<int>(c % static_cast<size_t>(slots));
            if (!convert(first, slot, end - first)) {
                failed.store(true, std::memory_order_release);
                return;
            }
            slot_chunk[slot].store(static_cast<int64_t>(c), std::memory_order_release);
        }
    }

    bool wait_chunk(size_t c, cudaEvent_t* evs) {
        const int slot = static_cast<int>(c % static_cast<size_t>(slots));
        while (freed + static_cast<size_t>(slots) <= c) {
            if (cudaEventSynchronize(evs[freed % static_cast<size_t>(slots)]) != cudaSuccess) return false;
            ++freed;
            available.store(static_cast<int64_t>(freed + static_cast<size_t>(slots)), std::memory_order_release);
        }
        for (;;) {
            if (slot_chunk[slot].load(std::memory_order_acquire) == static_cast<int64_t>(c)) return true;
            if (failed.load(std::memory_order_acquire)) return false;
            if (freed + static_cast<size_t>(slots) <= c + 2 && freed < c &&
                cudaEventQuery(evs[freed % static_cast<size_t>(slots)]) == cudaSuccess) {
                ++freed;
                available.store(static_cast<int64_t>(freed + static_cast<size_t>(slots)), std::memory_order_release);
            } else {
                __builtin_ia32_pause();
            }
        }
    }

    void poll_release(size_t up_to_inclusive, cudaEvent_t* evs) {
        while (freed <= up_to_inclusive &&
               cudaEventQuery(evs[freed % static_cast<size_t>(slots)]) == cudaSuccess) {
            ++freed;
            available.store(static_cast<int64_t>(freed + static_cast<size_t>(slots)), std::memory_order_release);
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
    uint8_t mode; // 0=normal, 1=bg0_64 (2*Reg+S16+S32), 2=rem_after_64, 3=bg0_64_s24 (1*Reg+S24+S32)
    bool operator==(const BandGraphKey& o) const {
        return in_ptr == o.in_ptr && out_ptr == o.out_ptr && tmp_ptr == o.tmp_ptr &&
               rows == o.rows && width == o.width && pitch == o.pitch &&
               steps == o.steps && dt == o.dt &&
               background == o.background && circular == o.circular && mode == o.mode;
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
    int r0_shift = 0;
    bool sparse64 = false;
    bool direct_d2h = false;
    int c20_first_bands = 0;
    bool want_triplets = false;
    bool background = false;
    int H = 0, W = 0, steps = 0;
    size_t cells = 0;
    size_t c20_off[MAX_FAST_BANDS]{};
    size_t sample_bytes = 0;
    HotSites sites{};
    bool has_sites = false;
    bool use_hot64 = false;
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
    uint8_t* h_up_base = nullptr;
    size_t h_up_bytes = 0;
    bool h_up_mmap = false;
    uint8_t* h_up_slot[GRID_SLOTS]{};
    uint8_t* h_dn_stage = nullptr;
    size_t h_dn_cap = 0;
    bool h_dn_mmap = false;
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
        int low_prio = 0, high_prio = 0;
        cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio);
        if (cudaStreamCreateWithPriority(&s_up, cudaStreamNonBlocking, high_prio) != cudaSuccess) return -1;
        if (cudaStreamCreateWithPriority(&s_comp, cudaStreamNonBlocking, high_prio) != cudaSuccess) return -1;
        if (cudaStreamCreateWithPriority(&s_dn, cudaStreamNonBlocking, low_prio) != cudaSuccess) return -1;
        constexpr size_t up_slot_stride = ((GRID_SLOT_CELLS * 3 + 64 + 4095) / 4096) * 4096;
        h_up_bytes = up_slot_stride * GRID_SLOTS;
        h_up_base = static_cast<uint8_t*>(lf_alloc_dma_pinned(h_up_bytes, h_up_mmap));
        if (!h_up_base) return -1;
        for (int i = 0; i < GRID_SLOTS; ++i) {
            if (cudaEventCreateWithFlags(&ev_up[i], cudaEventDisableTiming) != cudaSuccess) return -1;
            h_up_slot[i] = h_up_base + static_cast<size_t>(i) * up_slot_stride;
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
        auto cfg_max_smem = [](const void* fn) {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        };
        cfg_max_smem(reinterpret_cast<const void*>(fast_stencil_sweep_kernel<SWEEP_ROUNDS, 6, 12, SweepMode::Regular, false, false>));
        cfg_max_smem(reinterpret_cast<const void*>(fast_stencil_sweep_kernel<SWEEP_ROUNDS, 6, 12, SweepMode::Regular, true, false>));
        cfg_max_smem(reinterpret_cast<const void*>(fast_stencil_sweep_kernel<8, 4, 16, SweepMode::Background, false, false>));
        cfg_max_smem(reinterpret_cast<const void*>(fast_stencil_sweep_kernel<6, 4, 14, SweepMode::Span16, false, false>));
        cfg_max_smem(reinterpret_cast<const void*>(fast_stencil_sweep_kernel<6, 3, 16, SweepMode::Span16, false, false>));
        cfg_max_smem(reinterpret_cast<const void*>(fast_stencil_sweep_kernel<7, 4, 14, SweepMode::Span24, false, false>));
        cfg_max_smem(reinterpret_cast<const void*>(fast_stencil_sweep_kernel<7, 4, 14, SweepMode::Span32, false, false>));
        cfg_max_smem(reinterpret_cast<const void*>(fast_stencil_sweep_kernel<7, 3, 16, SweepMode::Span32, false, false>));
        cfg_max_smem(reinterpret_cast<const void*>(hot_patch_64x64_fused_kernel));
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

    bool pack_grid_chunk(const double* host_grid, size_t cells, size_t off, int slot, size_t len, bool triplet_mode, bool cached = true) {
        if (triplet_mode) {
            return host_pack_grid_triplets(host_grid + off, h_up_slot[slot], len, cached, cells - off);
        }
        return host_pack_grid_i24_fast(host_grid + off, h_up_slot[slot], len, cached, cells - off);
    }

    // Returns: 0 = ok, 1 = range overflow in packer, -1 = CUDA error.
    int upload_until(
        const double* host_grid,
        size_t cells,
        size_t& uploaded,
        size_t needed,
        bool triplet_mode,
        UploadPacker* packer,
        bool grid_cached = true) {
        needed = std::min(needed, cells);
        while (uploaded < needed) {
            size_t len = std::min(GRID_SLOT_CELLS, cells - uploaded);
            size_t idx = uploaded / GRID_SLOT_CELLS;
            int slot = static_cast<int>(idx % GRID_SLOTS);
            if (packer) {
                if (!packer->wait_chunk(idx, ev_up)) return 1;
            } else {
                if (idx >= static_cast<size_t>(GRID_SLOTS)) {
                    if (cudaEventSynchronize(ev_up[slot]) != cudaSuccess) return -1;
                }
                if (!pack_grid_chunk(host_grid, cells, uploaded, slot, len, triplet_mode, grid_cached)) {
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
            if (packer) packer->poll_release(idx, ev_up);
            uploaded += len;
        }
        return 0;
    }

    int choose_band_layout(int H, int W, int steps, double dt, bool out_pinned, bool background, BandRunPlan& plan, int N = 0) const {
        const size_t cells = static_cast<size_t>(H) * W;
        const bool force_c20 = (std::getenv("LF_FORCE_C20_D2H") != nullptr);
        const bool direct_d2h = (!force_c20) && out_pinned && (d2h_gbps == 0.0 || d2h_gbps >= 8.0 || cells <= 524288);
        const bool slow_link = (!direct_d2h) && (d2h_gbps > 0.0 && d2h_gbps < 4.0);
        const bool circular = (steps < 32) || (cells < 524288) || (steps > H / 5) || (H < 4 * SWEEP_TILE_ROWS);
        const bool sparse64_layout = (!circular) && (!background) && (!slow_link) && direct_d2h &&
                                     (H >= 1024) && (W >= 128) && (N > 0) && (N <= 3072) &&
                                     (steps >= 160) && (steps <= 240) && (((steps - 64) % 16) == 0) &&
                                     (dt >= 0.04) && (dt <= 0.052) &&
                                     (static_cast<double>(steps) * dt >= 5.4) &&
                                     (compact_groups(steps, dt) >= 3) &&
                                     (std::getenv("LF_NO_SPARSE64") == nullptr);

        int bands = 1;
        if (!circular) {
            if (slow_link || sparse64_layout || (!background && H >= 1024)) {
                bands = 6;
            } else {
                bands = 4;
            }
            bands = std::min(bands, std::min(MAX_FAST_BANDS, H / SWEEP_TILE_ROWS));
        }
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
            constexpr int b6_fast[] = {0, 14, 31, 50, 70, 87, 100};
            constexpr int b6_sp64[] = {0, 7, 23, 43, 63, 82, 100};
            constexpr int bg5[] = {0, 18, 42, 66, 88, 100};
            constexpr int bg4[] = {0, 22, 49, 74, 100};
            for (int k = 1; k < bands; ++k) {
                int end;
                if (background && bands == 5) end = static_cast<int>(static_cast<int64_t>(H) * bg5[k] / 100);
                else if (background && bands == 4) end = static_cast<int>(static_cast<int64_t>(H) * bg4[k] / 100);
                else if (bands == 6 && slow_link) end = static_cast<int>(static_cast<int64_t>(H) * b6_slow[k] / b6_slow[6]);
                else if (bands == 6) {
                    end = static_cast<int>(static_cast<int64_t>(H) * (sparse64_layout ? b6_sp64[k] : b6_fast[k]) / 100);
                }
                else if (bands == 5) end = static_cast<int>(static_cast<int64_t>(3 * k - 1) * H / 13);
                else end = static_cast<int>(static_cast<int64_t>(2 * k) * H / (2 * bands));
                if (!background && bands == 6 && !slow_link && H >= bands * 56) {
                    int owned_t = end - plan.edges[k - 1];
                    owned_t = ((owned_t + 2 * padding + 28) / 56) * 56 - 2 * padding;
                    end = plan.edges[k - 1] + owned_t;
                } else {
                    end = ((end + SWEEP_TILE_ROWS / 2) / SWEEP_TILE_ROWS) * SWEEP_TILE_ROWS;
                }
                plan.edges[k] = std::max(plan.edges[k - 1] + SWEEP_TILE_ROWS, std::min(end, H - (bands - k) * SWEEP_TILE_ROWS));
                if (plan.edges[k] >= H) plan.edges[k] = H - (bands - k);
            }
            plan.edges[bands] = H;
        }
        return bands;
    }

    static bool add_knode(
        cudaGraph_t g,
        cudaGraphNode_t& prev,
        void* func,
        dim3 grid,
        dim3 block,
        void** args) {
        cudaKernelNodeParams p{};
        p.func = func;
        p.gridDim = grid;
        p.blockDim = block;
        p.kernelParams = args;
        cudaGraphNode_t node = nullptr;
        const cudaGraphNode_t* deps = prev ? &prev : nullptr;
        size_t ndeps = prev ? 1 : 0;
        if (cudaGraphAddKernelNode(&node, g, deps, ndeps, &p) != cudaSuccess) return false;
        prev = node;
        return true;
    }

    static bool add_zero_node(cudaGraph_t g, cudaGraphNode_t& prev, int* d_flag) {
        cudaMemsetParams mp{};
        mp.dst = d_flag;
        mp.value = 0;
        mp.elementSize = 4;
        mp.width = 1;
        mp.height = 1;
        cudaGraphNode_t node = nullptr;
        const cudaGraphNode_t* deps = prev ? &prev : nullptr;
        size_t ndeps = prev ? 1 : 0;
        if (cudaGraphAddMemsetNode(&node, g, deps, ndeps, &mp) != cudaSuccess) return false;
        prev = node;
        return true;
    }

    static bool add_sweep_chain(
        cudaGraph_t g,
        cudaGraphNode_t& prev,
        float* start_cur,
        float* start_nxt,
        float* fb_tmp,
        float* final_dst,
        int rows,
        int width,
        float dt_f,
        int reg_steps,
        int n16,
        int n24,
        int n32) {
        struct Op { int kind; int cnt; }; // 0=Reg, 1=Span16, 2=Span32, 3=Span24
        Op ops[64];
        int nops = 0;
        for (int left = reg_steps; left > 0; left -= SWEEP_ROUNDS) {
            ops[nops++] = {0, std::min(left, SWEEP_ROUNDS)};
        }
        for (int i = 0; i < n16; ++i) ops[nops++] = {1, 6};
        for (int i = 0; i < n24; ++i) ops[nops++] = {3, 7};
        for (int i = 0; i < n32; ++i) ops[nops++] = {2, 7};
        if (nops == 0) return true;

        dim3 blk_reg((width + SWEEP_TILE_COLS - 1) / SWEEP_TILE_COLS, (rows + 55) / 56);
        dim3 blk_s16((width + SWEEP_TILE_COLS - 1) / SWEEP_TILE_COLS, (rows + 43) / 44);
        dim3 blk_s32((width + SWEEP_TILE_COLS - 1) / SWEEP_TILE_COLS, (rows + 41) / 42);

        float* cur = start_cur;
        float* nxt = start_nxt;
        const int* null_flag = nullptr;
        for (int k = 0; k < nops; ++k) {
            float* dst = nxt;
            if (k == nops - 1) {
                dst = final_dst;
            } else if (k == nops - 2 && nxt == final_dst) {
                // Ensure the last op's input (this op's dst) != final_dst so it can write straight to final_dst.
                dst = fb_tmp;
            }
            void* fn = nullptr;
            dim3 gdim;
            dim3 bdim;
            int cnt = ops[k].cnt;
            if (ops[k].kind == 0) {
                fn = reinterpret_cast<void*>(fast_stencil_sweep_kernel<SWEEP_ROUNDS, 6, 12, SweepMode::Regular, false, false>);
                gdim = blk_reg; bdim = dim3(384);
            } else if (ops[k].kind == 1) {
                fn = reinterpret_cast<void*>(fast_stencil_sweep_kernel<6, 4, 14, SweepMode::Span16, false, false>);
                gdim = blk_s16; bdim = dim3(448);
            } else if (ops[k].kind == 3) {
                fn = reinterpret_cast<void*>(fast_stencil_sweep_kernel<7, 4, 14, SweepMode::Span24, false, false>);
                gdim = blk_s32; bdim = dim3(448);
            } else {
                fn = reinterpret_cast<void*>(fast_stencil_sweep_kernel<7, 4, 14, SweepMode::Span32, false, false>);
                gdim = blk_s32; bdim = dim3(448);
            }
            float* src_arg = cur;
            float* dst_arg = dst;
            void* args[] = {&src_arg, &dst_arg, &rows, &width, &dt_f, &cnt, &null_flag};
            if (!add_knode(g, prev, fn, gdim, bdim, args)) return false;
            float* old_cur = cur;
            cur = dst;
            nxt = (old_cur == fb_tmp) ? ((dst == start_cur) ? start_nxt : start_cur) : old_cur;
        }
        return true;
    }

    const BandGraphEntry* get_graph(const BandGraphKey& key) {
        for (const auto& g : graphs) {
            if (g.exec && g.key == key) return &g;
        }
        if (graphs.size() >= 32) {
            if (graphs.front().exec) cudaGraphExecDestroy(graphs.front().exec);
            graphs.erase(graphs.begin());
        }
        const float dt_f = static_cast<float>(key.dt);
        float* in_p = static_cast<float*>(key.in_ptr);
        float* out_p = static_cast<float*>(key.out_ptr);
        float* fb_tmp = static_cast<float*>(key.tmp_ptr);

        if (key.mode == 1 || key.mode == 3) {
            // bg0_64: mode 3 uses 1*Reg(8)+1*Span24(24)+1*Span32(32)=64 (22 rds, 3 launches, steps>=160);
            // mode 1 uses 2*Reg(16)+1*Span16(16)+1*Span32(32)=64 (29 rds, 4 launches).
            const bool use_s24 = (key.mode == 3);
            cudaGraph_t graph = nullptr;
            if (cudaGraphCreate(&graph, 0) != cudaSuccess) return nullptr;
            cudaGraphNode_t prev = nullptr;
            const bool ok_chain = use_s24
                ? add_sweep_chain(graph, prev, in_p, out_p, fb_tmp, in_p, key.rows, key.width, dt_f, 8, 0, 1, 1)
                : add_sweep_chain(graph, prev, in_p, out_p, fb_tmp, in_p, key.rows, key.width, dt_f, 16, 1, 0, 1);
            if (!ok_chain) {
                cudaGraphDestroy(graph);
                return nullptr;
            }
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
                cudaGraphDestroy(graph);
                return nullptr;
            }
            cudaGraphDestroy(graph);
            BandGraphEntry e;
            e.key = key;
            e.exec = exec;
            e.final_in_out = false;
            graphs.push_back(e);
            return &graphs.back();
        }

        const int shortened = key.circular ? 0
                            : (key.mode == 2) ? (key.steps / 16)
                            : (key.background ? bg_groups(key.steps, key.dt) : compact_groups(key.steps, key.dt));

        if (!key.circular && !key.background && shortened > 0 && std::getenv("LF_NO_COND_GRAPH") == nullptr) {
            cudaGraph_t graph = nullptr;
            if (cudaGraphCreate(&graph, 0) != cudaSuccess) return nullptr;
            auto fail_g = [&]() -> const BandGraphEntry* { cudaGraphDestroy(graph); return nullptr; };
            cudaGraphNode_t prev = nullptr;
            int rows = key.rows, width = key.width, pitch = key.pitch;
            const int* null_flag = nullptr;
            dim3 blk_reg((width + SWEEP_TILE_COLS - 1) / SWEEP_TILE_COLS, (rows + 55) / 56);
            dim3 cblk((width + 255) / 256, rows);

            auto add_reg_sweeps = [&](float*& cur, float*& nxt, int n_steps) -> bool {
                for (int left = n_steps; left > 0; left -= SWEEP_ROUNDS) {
                    int cnt = std::min(left, SWEEP_ROUNDS);
                    float* s = cur; float* d = nxt;
                    float dt_arg = dt_f;
                    void* args[] = {&s, &d, &rows, &width, &dt_arg, &cnt, &null_flag};
                    void* fn = reinterpret_cast<void*>(fast_stencil_sweep_kernel<SWEEP_ROUNDS, 6, 12, SweepMode::Regular, false, false>);
                    if (!add_knode(graph, prev, fn, blk_reg, dim3(384), args)) return false;
                    std::swap(cur, nxt);
                }
                return true;
            };

            float* cur = in_p;
            float* nxt = out_p;
            float* final_dst = out_p;
            // Clean single-stage conditional graph at full_steps (= 64 for T=160).
            const int full_steps = key.steps - 16 * shortened;
            if (!add_reg_sweeps(cur, nxt, full_steps)) return fail_g();
            float u_lim = (key.dt > 0.052) ? 10.5f : 22.0f;
            float l_lim = (key.dt > 0.052) ? 15.0f : 36.0f;
            if (!add_zero_node(graph, prev, d_band_hot)) return fail_g();
            {
                float* fld = cur; int* hf = d_band_hot;
                void* cargs[] = {&fld, &rows, &width, &pitch, &u_lim, &l_lim, &hf};
                if (!add_knode(graph, prev, reinterpret_cast<void*>(check_smooth_band_kernel), cblk, dim3(256), cargs)) return fail_g();
            }
            cudaGraphConditionalHandle h_s64, h_h64;
            if (cudaGraphConditionalHandleCreate(&h_s64, graph, 0, 0) != cudaSuccess) return fail_g();
            if (cudaGraphConditionalHandleCreate(&h_h64, graph, 0, 0) != cudaSuccess) return fail_g();
            {
                int* hf = d_band_hot;
                void* sargs[] = {&hf, &h_s64, &h_h64};
                if (!add_knode(graph, prev, reinterpret_cast<void*>(set_cond_handles_kernel), dim3(1), dim3(1), sargs)) return fail_g();
            }
            cudaGraphNode_t fork_node = prev;
            int n32 = (shortened >= 4 && key.dt <= 0.052) ? ((shortened - 2) / 2) : 0;
            int n16 = shortened - 2 * n32;
            {
                cudaGraphNodeParams p_if{};
                p_if.type = cudaGraphNodeTypeConditional;
                p_if.conditional.handle = h_s64;
                p_if.conditional.type = cudaGraphCondTypeIf;
                p_if.conditional.size = 1;
                cudaGraphNode_t ns = nullptr;
                if (cudaGraphAddNode(&ns, graph, &fork_node, 1, &p_if) != cudaSuccess) return fail_g();
                cudaGraphNode_t bp = nullptr;
                if (!add_sweep_chain(p_if.conditional.phGraph_out[0], bp, cur, nxt, fb_tmp, final_dst, rows, width, dt_f, 0, n16, 0, n32)) return fail_g();
            }
            {
                cudaGraphNodeParams p_if{};
                p_if.type = cudaGraphNodeTypeConditional;
                p_if.conditional.handle = h_h64;
                p_if.conditional.type = cudaGraphCondTypeIf;
                p_if.conditional.size = 1;
                cudaGraphNode_t nh = nullptr;
                if (cudaGraphAddNode(&nh, graph, &fork_node, 1, &p_if) != cudaSuccess) return fail_g();
                cudaGraphNode_t bp = nullptr;
                if (!add_sweep_chain(p_if.conditional.phGraph_out[0], bp, cur, nxt, fb_tmp, final_dst, rows, width, dt_f, 16 * shortened, 0, 0, 0)) return fail_g();
            }

            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
                cudaGraphDestroy(graph);
                return nullptr;
            }
            cudaGraphDestroy(graph);
            BandGraphEntry e;
            e.key = key;
            e.exec = exec;
            e.final_in_out = true;
            graphs.push_back(e);
            return &graphs.back();
        }

        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(s_comp, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return nullptr;

        float* cur = in_p;
        float* nxt = out_p;
        dim3 blocks((key.width + SWEEP_TILE_COLS - 1) / SWEEP_TILE_COLS,
                    (key.rows + 55) / 56);
        const bool use_bg_s16 = (key.dt <= 0.055);
        dim3 blk_bg((key.width + SWEEP_TILE_COLS - 1) / SWEEP_TILE_COLS,
                    use_bg_s16 ? ((key.rows + 43) / 44) : ((key.rows + 47) / 48));
        dim3 blk_s16((key.width + SWEEP_TILE_COLS - 1) / SWEEP_TILE_COLS,
                     (key.rows + 35) / 36);
        dim3 blk_s32((key.width + SWEEP_TILE_COLS - 1) / SWEEP_TILE_COLS,
                     (key.rows + 41) / 42);

        const int full_steps = key.steps - 16 * shortened;

        for (int left = full_steps; left > 0; left -= SWEEP_ROUNDS) {
            int cnt = std::min(left, SWEEP_ROUNDS);
            if (key.circular) {
                fast_stencil_sweep_kernel<SWEEP_ROUNDS, 6, 12, SweepMode::Regular, true, false>
                    <<<blocks, 384, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, cnt, nullptr);
            } else {
                fast_stencil_sweep_kernel<SWEEP_ROUNDS, 6, 12, SweepMode::Regular, false, false>
                    <<<blocks, 384, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, cnt, nullptr);
            }
            std::swap(cur, nxt);
        }

        if (shortened > 0) {
            if (key.background) {
                if (use_bg_s16) {
                    const int bg_n32 = (shortened >= 4) ? 1 : 0;
                    const int bg_n16 = shortened - 2 * bg_n32;
                    for (int g = 0; g < bg_n16; ++g) {
                        fast_stencil_sweep_kernel<6, 4, 14, SweepMode::Span16, false, false>
                            <<<blk_bg, 448, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, 6, nullptr);
                        std::swap(cur, nxt);
                    }
                    for (int g = 0; g < bg_n32; ++g) {
                        fast_stencil_sweep_kernel<7, 4, 14, SweepMode::Span32, false, false>
                            <<<blk_s32, 448, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, 7, nullptr);
                        std::swap(cur, nxt);
                    }
                } else {
                    for (int g = 0; g < shortened; ++g) {
                        fast_stencil_sweep_kernel<8, 4, 16, SweepMode::Background, false, false>
                            <<<blk_bg, 512, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, 8, nullptr);
                        std::swap(cur, nxt);
                    }
                }
            } else {
                const int n32 = (shortened >= 4 && key.dt <= 0.052) ? ((shortened - 2) / 2) : 0;
                const int n16 = shortened - 2 * n32;
                const float u_lim = (key.dt > 0.052) ? 10.5f : 22.0f;
                const float l_lim = (key.dt > 0.052) ? 15.0f : 36.0f;
                cudaMemsetAsync(d_band_hot, 0, sizeof(int), s_comp);
                dim3 cblk((key.width + 255) / 256, key.rows);
                check_smooth_band_kernel<<<cblk, 256, 0, s_comp>>>(cur, key.rows, key.width, key.pitch, u_lim, l_lim, d_band_hot);
                for (int g = 0; g < n16; ++g) {
                    fast_stencil_sweep_kernel<6, 3, 16, SweepMode::Span16, false, false>
                        <<<blk_s16, 512, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, 6, d_band_hot);
                    fast_stencil_sweep_kernel<8, 6, 12, SweepMode::Fallback, false, false>
                        <<<blocks, 384, 0, s_comp>>>(cur, fb_tmp, key.rows, key.width, dt_f, 8, d_band_hot);
                    fast_stencil_sweep_kernel<8, 6, 12, SweepMode::Fallback, false, false>
                        <<<blocks, 384, 0, s_comp>>>(fb_tmp, nxt, key.rows, key.width, dt_f, 8, d_band_hot);
                    std::swap(cur, nxt);
                }
                for (int g = 0; g < n32; ++g) {
                    fast_stencil_sweep_kernel<7, 4, 14, SweepMode::Span32, false, false>
                        <<<blk_s32, 448, 0, s_comp>>>(cur, nxt, key.rows, key.width, dt_f, 7, d_band_hot);
                    fast_stencil_sweep_kernel<8, 6, 12, SweepMode::Fallback, false, false>
                        <<<blocks, 384, 0, s_comp>>>(cur, fb_tmp, key.rows, key.width, dt_f, 8, d_band_hot);
                    fast_stencil_sweep_kernel<8, 6, 12, SweepMode::Fallback, false, false>
                        <<<blocks, 384, 0, s_comp>>>(fb_tmp, cur, key.rows, key.width, dt_f, 8, d_band_hot);
                    fast_stencil_sweep_kernel<8, 6, 12, SweepMode::Fallback, false, false>
                        <<<blocks, 384, 0, s_comp>>>(cur, fb_tmp, key.rows, key.width, dt_f, 8, d_band_hot);
                    fast_stencil_sweep_kernel<8, 6, 12, SweepMode::Fallback, false, false>
                        <<<blocks, 384, 0, s_comp>>>(fb_tmp, nxt, key.rows, key.width, dt_f, 8, d_band_hot);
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
        e.final_in_out = (cur == out_p);
        graphs.push_back(e);
        return &graphs.back();
    }

    // Submits all H2D/compute/D2H ops without blocking on D2H or CPU c20 decode.
    // Returns: 0 = submitted (caller MUST call run_bands_finish outside team_run),
    //          1 = triplet overflow (retry with want_triplets=false),
    //          2 = hard overflow/error (streams synced cleanly; fallback to v11).
    template <class StartAttnStream, class FinishAttn, class CheckBg>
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
        StartAttnStream&& start_attn_stream,
        int early_bg_bands,
        FinishAttn&& finish_attention,
        bool call_finish_if_not_bg,
        CheckBg&& check_bg_fn,
        BandRunPlan& plan,
        bool* out_attn_refined = nullptr,
        bool* out_attn_streamed = nullptr) {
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

        choose_band_layout(H, W, steps, dt, out_pinned, background, plan, N);
        const int bands = plan.bands;
        const int padding = plan.padding;
        const size_t cells = plan.cells;
        const bool direct_d2h = plan.direct_d2h;
        const bool sparse64_cand = (!background) && (N > 0) && (N <= 3072) && (bands >= 4) &&
                                   (H >= 512) && (W >= 128) && (padding == SWEEP_HALO) &&
                                   (steps >= 160) && (steps <= 240) && (((steps - 64) % 16) == 0) &&
                                   (dt >= 0.04) && (dt <= 0.052) &&
                                   (static_cast<double>(steps) * dt >= 5.4) &&
                                   (compact_groups(steps, dt) >= 3) &&
                                   (std::getenv("LF_NO_SPARSE64") == nullptr);
        plan.sparse64 = sparse64_cand;
        plan.r0_shift = sparse64_cand ? SWEEP_HALO : 0;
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
        const int c20_first = (sparse64_cand && direct_d2h && cells >= 3000000) ? 4 : 0;
        plan.c20_first_bands = c20_first;
        const bool need_f64_out = direct_d2h && (c20_first < bands);
        const bool need_c20_out = (!direct_d2h) || (c20_first > 0);
        const bool grid_cached = (background || cells < 3000000);
        if (need_f64_out) {
            if (!ensure_dev(d_out_f64, d_out_f64_cap, cells)) { cleanup_ev(); return 2; }
        }
        if (need_c20_out) {
            size_t c20_max = ((cells + lf20::GROUP - 1) / lf20::GROUP) * lf20::BYTES_PER_GROUP + 64;
            if (!ensure_dev(d_out_c20, d_out_c20_cap, c20_max)) { cleanup_ev(); return 2; }
            if (c20_max > h_dn_cap) {
                size_t ncap = std::max(c20_max, h_dn_cap + h_dn_cap / 2);
                if (h_dn_stage) lf_free_dma_pinned(h_dn_stage, h_dn_cap, h_dn_mmap);
                h_dn_stage = static_cast<uint8_t*>(lf_alloc_dma_pinned(ncap, h_dn_mmap));
                if (!h_dn_stage) { h_dn_cap = 0; cleanup_ev(); return 2; }
                h_dn_cap = ncap;
            }
        }

        if (plan.has_sites) {
            size_t pneed = static_cast<size_t>(sites->count) * PATCH_SIZE;
            if (!ensure_dev(d_patch0, d_patch_cap, pneed * 2)) { cleanup_ev(); return 2; }
            d_patch1 = d_patch0 + pneed;
            if (!ensure_pinned(h_sites_stage, h_sites_cap, static_cast<size_t>(sites->count) * PATCH_INNER_SIZE)) { cleanup_ev(); return 2; }
        }

        if (cudaMemsetAsync(d_ovf, 0, sizeof(int), s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
        if (need_c20_out && cudaMemsetAsync(d_c20_cnt, 0, sizeof(uint32_t), s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
        if (plan.prof_sf) cudaEventRecord(plan.pe0, s_comp);

        bool attn_waited = false;
        int sample_band = bands - 1;
        size_t c20_cur = 0;
        bool bg_fin_called = false;
        bool attn_streamed = false;
        const int early_bg = (background && bands >= 4 && early_bg_bands > 0)
                                 ? std::min(early_bg_bands, bands)
                                 : 0;

        if (early_bg == 0) {
            start_attn_stream();
            attn_streamed = true;
            if (out_attn_streamed) *out_attn_streamed = true;
        }
        if (!background && call_finish_if_not_bg) {
            finish_attention();
            if (out_attn_refined) *out_attn_refined = true;
        }

        for (int b = 0; b < bands; ++b) {
            const int r0 = (plan.edges[b] + plan.r0_shift) % H;
            const int owned = plan.edges[b + 1] - plan.edges[b];
            const int brows = owned + 2 * padding;
            const size_t finish = (sparse64_cand && (b == bands - 1 || r0 + brows + SWEEP_HALO > H))
                                      ? cells
                                      : std::min(cells, static_cast<size_t>(r0 + brows + (sparse64_cand ? SWEEP_HALO : 0)) * W);

            int urc = upload_until(host_grid, cells, uploaded_io, finish, want_triplets, packer, grid_cached);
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

            const float* final_ptr = nullptr;
            if (sparse64_cand) {
                const size_t total_seed = static_cast<size_t>(brows) * W;
                int sblks = std::min(1024, std::max(1, static_cast<int>((total_seed + 255) / 256)));
                seed_band_kernel<<<sblks, 256, 0, s_comp>>>(
                    d_packed_in, nullptr, d_buf0,
                    H, W, pitch, r0, brows, trip_cells, want_triplets, d_ovf);

                const uint8_t bg_mode = (steps >= 160) ? 3 : 1;
                BandGraphKey bg_key{d_buf0, d_buf1, d_buf_fb, brows, W, pitch, 64, dt, false, false, bg_mode};
                const BandGraphEntry* ge_bg = get_graph(bg_key);
                if (!ge_bg || cudaGraphLaunch(ge_bg->exec, s_comp) != cudaSuccess) {
                    cudaStreamSynchronize(s_comp);
                    cudaStreamSynchronize(s_dn);
                    cudaStreamSynchronize(s_up);
                    cleanup_ev();
                    return 2;
                }

                if (!attn_waited) {
                    if (ev_attn_done && cudaStreamWaitEvent(s_comp, ev_attn_done, 0) != cudaSuccess) { cleanup_ev(); return 2; }
                    if (scatter_deposits) {
                        int sb = std::min(256, std::max(1, (N + 255) / 256));
                        scatter_deposits_f64_kernel<<<sb, 256, 0, s_comp>>>(d_energy, d_coords, d_deposits, N, W);
                    }
                    attn_waited = true;
                }

                sparse_64step_shfl_band_dt_kernel<0><<<N, 256, 0, s_comp>>>(
                    d_packed_in, d_deposits, d_coords, d_buf0,
                    H, W, pitch, r0, brows, static_cast<float>(dt), trip_cells, want_triplets, d_ovf);

                BandGraphKey rem_key{d_buf0, d_buf1, d_buf_fb, brows, W, pitch, steps - 64, dt, false, false, 2};
                const BandGraphEntry* ge_rem = get_graph(rem_key);
                if (!ge_rem || cudaGraphLaunch(ge_rem->exec, s_comp) != cudaSuccess) {
                    cudaStreamSynchronize(s_comp);
                    cudaStreamSynchronize(s_dn);
                    cudaStreamSynchronize(s_up);
                    if (scatter_deposits) {
                        int sb = std::min(256, std::max(1, (N + 255) / 256));
                        clear_deposits_f64_kernel<<<sb, 256, 0, s_comp>>>(d_coords, d_deposits, N, W);
                        cudaStreamSynchronize(s_comp);
                    }
                    cleanup_ev();
                    return 2;
                }
                final_ptr = (ge_rem->final_in_out ? d_buf1 : d_buf0) + static_cast<size_t>(padding) * pitch;
            } else {
                if (!background && !attn_waited) {
                    if (ev_attn_done && cudaStreamWaitEvent(s_comp, ev_attn_done, 0) != cudaSuccess) { cleanup_ev(); return 2; }
                    if (scatter_deposits) {
                        int sb = std::min(256, std::max(1, (N + 255) / 256));
                        scatter_deposits_f64_kernel<<<sb, 256, 0, s_comp>>>(d_energy, d_coords, d_deposits, N, W);
                    }
                    attn_waited = true;
                }

                const size_t total_seed = static_cast<size_t>(brows) * W;
                int sblks = std::min(1024, std::max(1, static_cast<int>((total_seed + 255) / 256)));
                seed_band_kernel<<<sblks, 256, 0, s_comp>>>(
                    d_packed_in, background ? nullptr : d_deposits, d_buf0,
                    H, W, pitch, r0, brows, trip_cells, want_triplets, d_ovf);

                BandGraphKey key{d_buf0, d_buf1, d_buf_fb, brows, W, pitch, steps, dt, background, bands == 1, 0};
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

                final_ptr = (ge->final_in_out ? d_buf1 : d_buf0) + static_cast<size_t>(padding) * pitch;
            }
            const size_t out_elems = static_cast<size_t>(owned) * W;
            const size_t dest = (static_cast<size_t>(r0 + padding) * W) % cells;
            const size_t first = std::min(out_elems, cells - dest);
            int oblks = std::min(1024, std::max(1, static_cast<int>((out_elems + 255) / 256)));

            const bool use_c20_band = (!direct_d2h) || (b < c20_first);
            if (!use_c20_band) {
                double* d_dst = d_out_f64 + static_cast<size_t>(plan.edges[b]) * W;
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

            if (early_bg > 0 && !attn_streamed && b == early_bg - 1) {
                start_attn_stream();
                attn_streamed = true;
                if (out_attn_streamed) *out_attn_streamed = true;
            }

            // Launch refine + hotspot patches after Band (bands-1) D2H.
            const int trigger_b = bands - 1;
            if (plan.has_sites && b == trigger_b) {
                if (b < bands - 1) {
                    int urc_rest = upload_until(host_grid, cells, uploaded_io, cells, want_triplets, packer, grid_cached);
                    if (urc_rest != 0) {
                        cudaStreamSynchronize(s_up);
                        cudaStreamSynchronize(s_comp);
                        cudaStreamSynchronize(s_dn);
                        cleanup_ev();
                        return (urc_rest == 1 && want_triplets) ? 1 : 2;
                    }
                }
                if (!attn_streamed) {
                    start_attn_stream();
                    attn_streamed = true;
                    if (out_attn_streamed) *out_attn_streamed = true;
                }
                if (!bg_fin_called) {
                    finish_attention();
                    bg_fin_called = true;
                    if (out_attn_refined) *out_attn_refined = true;
                }
                if (steps <= 128) {
                    hot_patch_64x64_fused_kernel<<<sites->count, 512, 0, s_comp>>>(
                        d_packed_in, d_deposits, d_patch0, H, W, *sites, steps,
                        static_cast<float>(dt), trip_cells, want_triplets, d_ovf);
                    if (cudaEventRecord(ev_sites_done, s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
                    d_patch1 = d_patch0;
                    plan.use_hot64 = true;
                } else {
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
                    plan.use_hot64 = false;
                }
            }
        }
        if (!attn_streamed) {
            start_attn_stream();
            attn_streamed = true;
            if (out_attn_streamed) *out_attn_streamed = true;
        }
        if (background && !bg_fin_called) {
            finish_attention();
            if (out_attn_refined) *out_attn_refined = true;
        }

        if (plan.prof_sf) { cudaEventRecord(plan.pe2, s_comp); cudaEventRecord(plan.pe3, s_dn); }

        if (plan.has_sites) {
            if (cudaStreamWaitEvent(s_dn, ev_sites_done, 0) != cudaSuccess) { cleanup_ev(); return 2; }
            const size_t site_copy_elems = plan.use_hot64
                ? (static_cast<size_t>(sites->count) * HOT64_INNER_SIZE)
                : (static_cast<size_t>(sites->count) * PATCH_INNER_SIZE);
            if (cudaMemcpyAsync(h_sites_stage, d_patch1,
                                site_copy_elems * sizeof(float),
                                cudaMemcpyDeviceToHost, s_dn) != cudaSuccess) { cleanup_ev(); return 2; }
        }
        if (scatter_deposits || plan.has_sites || !background) {
            int sb = std::min(256, std::max(1, (N + 255) / 256));
            if (plan.has_sites) cudaStreamWaitEvent(s_comp, ev_sites_done, 0);
            if (N > 0) clear_deposits_f64_kernel<<<sb, 256, 0, s_comp>>>(d_coords, d_deposits, N, W);
        }
        if (need_c20_out) {
            if (cudaMemcpyAsync(h_c20_cnt, d_c20_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost, s_comp) != cudaSuccess) { cleanup_ev(); return 2; }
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
        const int n_c20 = plan.direct_d2h ? plan.c20_first_bands : plan.bands;
        const bool use_dec_nt = (std::getenv("LF_C20_DEC_NT") != nullptr)
                                    ? (std::atoi(std::getenv("LF_C20_DEC_NT")) != 0)
                                    : (plan.cells >= 524288);
        if (n_c20 > 0) {
            for (int b = 0; b < n_c20; ++b) {
                if (cudaEventSynchronize(ev_dn_done[b]) != cudaSuccess) { cleanup_ev(); return false; }
                const int r0 = (plan.edges[b] + plan.r0_shift) % plan.H;
                const int owned = plan.edges[b + 1] - plan.edges[b];
                const size_t out_elems = static_cast<size_t>(owned) * plan.W;
                const size_t dest = (static_cast<size_t>(r0 + plan.padding) * plan.W) % plan.cells;
                const size_t first = std::min(out_elems, plan.cells - dest);
                if (first == out_elems) {
                    host_c20_to_f64(h_dn_stage + plan.c20_off[b], out_grid + dest, out_elems, use_dec_nt);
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
            std::fprintf(stderr, "[SF] %dx%d T=%d bg=%d bands=%d trip=%d direct=%d c20b=%d gbps=%.2f last_hot=%d ovf=%d | wait=%.2f comp=%.2f dn=%.2f dec=%.2f tot_rb=%.2f\n",
                         plan.H, plan.W, plan.steps, plan.background?1:0, plan.bands, plan.want_triplets?1:0, plan.direct_d2h?1:0, plan.c20_first_bands, d2h_gbps, last_hot, *h_ovf, ms_wait, ms_comp, ms_dn, t_dec1-t_dec0, now_ms()-plan.t_r0);
        }
        cleanup_ev();

        if (*h_ovf != 0 || (plan.has_ext_invalid && *plan.h_ext_invalid != 0)) {
            return false;
        }
        if (n_c20 > 0 && *h_c20_cnt > 0) {
            uint32_t cnt = std::min(*h_c20_cnt, C20_OVF_CAP);
            cudaMemcpy(h_c20_idx, d_c20_idx, cnt * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_c20_val, d_c20_val, cnt * sizeof(float), cudaMemcpyDeviceToHost);
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t idx = h_c20_idx[i];
                if (idx < plan.cells) out_grid[idx] = static_cast<double>(h_c20_val[i]);
            }
        }
        if (plan.has_sites) {
            if (plan.use_hot64) {
                overlay_sites_cpu_40(out_grid, h_sites_stage, plan.sites, plan.H, plan.W);
            } else {
                overlay_sites_cpu(out_grid, h_sites_stage, plan.sites, plan.H, plan.W);
            }
        }
        return true;
    }
};

} // namespace sf
