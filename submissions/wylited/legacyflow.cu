#include "legacyflow.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,\
                         cudaGetErrorString(err_));                           \
            return -1;                                                        \
        }                                                                     \
    } while (0)

#define CUBLAS_CHECK(call)                                                    \
    do {                                                                      \
        cublasStatus_t st_ = (call);                                          \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                   \
            std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__,        \
                         __LINE__, static_cast<int>(st_));                    \
            return -1;                                                        \
        }                                                                     \
    } while (0)

namespace {

static constexpr size_t CHUNK_ELEMS = 131072;        // 384 KB int24 / 512 KB FP32 / 1 MB FP64 per stage
static constexpr int P_CHUNK_ROWS = 1024;
static constexpr size_t MIN_INT24_GRID_ELEMS = 524288;
static constexpr size_t MIN_PI32_ELEMS = 131072;
static constexpr int SH_HT_CAP = 512;
static constexpr int MAX_TOP_PER_ROW = 1024;
static constexpr float SPLIT_U_THR = 7.0f;
static constexpr uint64_t EMPTY_KEY = ~0ULL;

struct TopEntry {
    uint32_t col;
    float weight;
};
static constexpr float INT24_RANGE_F = 2.0f;
static constexpr float INT24_Q_SCALE_F = 8388607.0f / 2.0f;
static constexpr float INT24_DEQ_SCALE_F = 2.0f / 8388607.0f;

struct AttnStats {
    double max_abs_p;
    double max_energy;
    int all_finite;
    int pad;
};

struct OzakiStats {
    double max_q_norm;
    double max_p_norm;
    double max_q_rem;
    double max_p_rem;
    double max_q1_norm;
    double max_q2_norm;
    double max_p1_norm;
    double max_p2_norm;
    double max_abs_p;
    int all_finite;
    int pad;
};

struct Workspace {
    bool initialized = false;
    int profile = 0;
    int force_fp64_grid = 0;
    int force_engine = 0;  // 0=auto, 1=Ozaki cuBLAS, 2=FP64
    int oz_bstrip = 4096;
    int no_int24 = 0;
    int no_pi32 = 0;
    int no_split_u = 0;

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream_attn = nullptr;
    cudaStream_t stream_grid = nullptr;
    cudaEvent_t ev_attn_done = nullptr;
    cudaEvent_t ev_stats_done = nullptr;
    cudaEvent_t ev_oz_stats_done = nullptr;
    cudaEvent_t ev_top_ovf = nullptr;
    cudaEvent_t ev_stage_h2d[2] = {nullptr, nullptr};
    cudaEvent_t ev_stage_d2h[2] = {nullptr, nullptr};
    cudaEvent_t ev_p_h2d[2] = {nullptr, nullptr};
    cudaEvent_t ev_ovf_cnt = nullptr;

    // Pinned host staging
    void* h_grid_stage[2] = {nullptr, nullptr};
    size_t h_grid_stage_bytes = 0;
    int32_t* h_p_stage_q[2] = {nullptr, nullptr};
    double* h_p_stage_s[2] = {nullptr, nullptr};
    size_t h_p_stage_q_cap = 0;
    size_t h_p_stage_s_cap = 0;

    double* h_energy_stage = nullptr;
    size_t h_energy_cap = 0;
    char* h_pmc_stage = nullptr;
    size_t h_pmc_cap = 0;
    AttnStats* h_stats = nullptr;
    OzakiStats* h_oz_stats = nullptr;
    int* h_top_ovf = nullptr;
    uint32_t* h_ovf_count = nullptr;
    uint32_t* h_ovf_idx = nullptr;
    float* h_ovf_val = nullptr;
    size_t ovf_cap = 0;

    // Device buffers (grow-only)
    double* d_P = nullptr;
    size_t d_P_cap = 0;
    int32_t* d_P_i32 = nullptr;
    size_t d_P_i32_cap = 0;
    double* d_P_scale = nullptr;
    size_t d_P_scale_cap = 0;
    double* d_M = nullptr;
    size_t d_M_cap = 0;
    double* d_Q = nullptr;
    size_t d_Q_cap = 0;
    int64_t* d_coords = nullptr;
    size_t d_coords_cap = 0;
    double* d_energy = nullptr;
    size_t d_energy_cap = 0;
    AttnStats* d_stats = nullptr;
    OzakiStats* d_oz_stats = nullptr;

    // Engine 1: Stacked-K 3-slice Ozaki cublasGemmEx + U_FP32_SGEMM
    half* d_Q5 = nullptr;
    size_t d_Q5_cap = 0;
    half* d_P5 = nullptr;
    size_t d_P5_cap = 0;
    half* d_Ph_raw = nullptr;
    size_t d_Ph_raw_cap = 0;
    float* d_P_f32 = nullptr;
    size_t d_P_f32_cap = 0;
    double* d_sq = nullptr;
    size_t d_sq_cap = 0;
    double* d_sp = nullptr;
    size_t d_sp_cap = 0;

    float* d_S_hi = nullptr;
    size_t d_S_hi_cap = 0;
    float* d_S_lo = nullptr;
    size_t d_S_lo_cap = 0;
    half* d_A_tail_h = nullptr;
    size_t d_A_tail_h_cap = 0;
    float* d_U_tail = nullptr;
    size_t d_U_tail_cap = 0;
    TopEntry* d_top_entries = nullptr;
    size_t d_top_entries_cap = 0;
    uint32_t* d_top_cnt = nullptr;
    size_t d_top_cnt_cap = 0;
    int* d_top_ovf = nullptr;
    float* d_U_f32 = nullptr;
    size_t d_U_f32_cap = 0;
    double* d_row_sum = nullptr;
    size_t d_row_sum_cap = 0;

    // Engine 2 FP64 strip buffers
    double* d_S_strip = nullptr;
    size_t d_S_strip_cap = 0;
    double* d_U_strip = nullptr;
    size_t d_U_strip_cap = 0;

    // Grid ping-pong + int24 + overflow buffers
    void* d_grid0 = nullptr;
    void* d_grid1 = nullptr;
    size_t d_grid_bytes_cap = 0;
    uint8_t* d_grid_i24 = nullptr;
    size_t d_grid_i24_bytes_cap = 0;
    uint32_t* d_ovf_count = nullptr;
    uint32_t* d_ovf_idx = nullptr;
    float* d_ovf_val = nullptr;

    // Global FP64 scatter hash table
    uint64_t* d_ht_keys = nullptr;
    double* d_ht_vals = nullptr;
    size_t d_ht_cap = 0;
};

static Workspace g_ws;

template <typename T>
int ensure_dev(T*& ptr, size_t& cap, size_t needed) {
    if (needed <= cap) return 0;
    size_t new_cap = std::max(needed, cap * 2);
    if (ptr) CUDA_CHECK(cudaFree(ptr));
    ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, new_cap * sizeof(T)));
    cap = new_cap;
    return 0;
}

template <typename T>
int ensure_pinned(T*& ptr, size_t& cap, size_t needed) {
    if (needed <= cap) return 0;
    size_t new_cap = std::max(needed, cap * 2);
    if (ptr) CUDA_CHECK(cudaFreeHost(ptr));
    ptr = nullptr;
    CUDA_CHECK(cudaHostAlloc(&ptr, new_cap * sizeof(T), cudaHostAllocDefault));
    cap = new_cap;
    return 0;
}

int ensure_ovf(size_t needed) {
    if (needed <= g_ws.ovf_cap) return 0;
    size_t new_cap = std::max(needed, g_ws.ovf_cap * 2);
    if (g_ws.d_ovf_idx) CUDA_CHECK(cudaFree(g_ws.d_ovf_idx));
    if (g_ws.d_ovf_val) CUDA_CHECK(cudaFree(g_ws.d_ovf_val));
    if (g_ws.h_ovf_idx) CUDA_CHECK(cudaFreeHost(g_ws.h_ovf_idx));
    if (g_ws.h_ovf_val) CUDA_CHECK(cudaFreeHost(g_ws.h_ovf_val));
    CUDA_CHECK(cudaMalloc(&g_ws.d_ovf_idx, new_cap * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_ovf_val, new_cap * sizeof(float)));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_ovf_idx, new_cap * sizeof(uint32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_ovf_val, new_cap * sizeof(float), cudaHostAllocDefault));
    g_ws.ovf_cap = new_cap;
    return 0;
}

static size_t next_pow2(size_t v) {
    size_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

__device__ __forceinline__ double warp_reduce_max(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmax(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ double atomicMaxDoublePos(double* addr, double val) {
    if (val <= 0.0) return 0.0;
    unsigned long long* ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *ull;
    unsigned long long assumed;
    unsigned long long v = __double_as_longlong(val);
    do {
        assumed = old;
        if (assumed >= v) break;
        old = atomicCAS(ull, assumed, v);
    } while (assumed != old);
    return __longlong_as_double(old);
}

// -----------------------------------------------------------------------------
// PCIe Compression / Decompression Kernels
// -----------------------------------------------------------------------------
__global__ void unpack_p_i32_to_f64_kernel(
    const int32_t* __restrict__ q,
    const double* __restrict__ scale,
    double* __restrict__ P,
    int rows,
    int D) {
    size_t total = static_cast<size_t>(rows) * D;
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        int r = static_cast<int>(idx / D);
        P[idx] = static_cast<double>(q[idx]) * scale[r];
    }
}

__device__ __forceinline__ int32_t load_i24_dev(const uint8_t* p) {
    uint32_t u = static_cast<uint32_t>(p[0]) |
                 (static_cast<uint32_t>(p[1]) << 8) |
                 (static_cast<uint32_t>(p[2]) << 16);
    return static_cast<int32_t>(u << 8) >> 8;
}

__device__ __forceinline__ void store_i24_dev(uint8_t* p, int32_t q) {
    uint32_t u = static_cast<uint32_t>(max(-8388607, min(8388607, q)));
    p[0] = static_cast<uint8_t>(u & 0xFFu);
    p[1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((u >> 16) & 0xFFu);
}

__global__ void unpack_int24_to_f32_kernel(
    const uint8_t* __restrict__ src3,
    float* __restrict__ dst,
    size_t n) {
    size_t n4 = n >> 2;
    const uint32_t* src_w = reinterpret_cast<const uint32_t*>(src3);
    for (size_t g = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         g < n4;
         g += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t w0 = src_w[g * 3 + 0];
        uint32_t w1 = src_w[g * 3 + 1];
        uint32_t w2 = src_w[g * 3 + 2];
        int32_t q0 = static_cast<int32_t>(w0 << 8) >> 8;
        int32_t q1 = static_cast<int32_t>(((w0 >> 24) | (w1 << 8)) << 8) >> 8;
        int32_t q2 = static_cast<int32_t>(((w1 >> 16) | (w2 << 16)) << 8) >> 8;
        int32_t q3 = static_cast<int32_t>(w2) >> 8;
        float4 f;
        f.x = static_cast<float>(q0) * INT24_DEQ_SCALE_F;
        f.y = static_cast<float>(q1) * INT24_DEQ_SCALE_F;
        f.z = static_cast<float>(q2) * INT24_DEQ_SCALE_F;
        f.w = static_cast<float>(q3) * INT24_DEQ_SCALE_F;
        reinterpret_cast<float4*>(dst)[g] = f;
    }
    size_t tail = n4 << 2;
    if (blockIdx.x == 0 && threadIdx.x < (n - tail)) {
        size_t i = tail + threadIdx.x;
        dst[i] = static_cast<float>(load_i24_dev(src3 + i * 3)) * INT24_DEQ_SCALE_F;
    }
}

__global__ void pack_f32_to_int24_ovf_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst3,
    size_t n,
    uint32_t* __restrict__ ovf_count,
    uint32_t* __restrict__ ovf_idx,
    float* __restrict__ ovf_val,
    uint32_t ovf_cap) {
    size_t n4 = n >> 2;
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(dst3);
    const float4* src_v = reinterpret_cast<const float4*>(src);

    for (size_t g = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         g < n4;
         g += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float4 v = src_v[g];
        float vals[4] = {v.x, v.y, v.z, v.w};
        uint32_t u[4];
        size_t base = g << 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float x = vals[k];
            if (!isfinite(x) || fabsf(x) > INT24_RANGE_F) {
                uint32_t pos = atomicAdd(ovf_count, 1u);
                if (pos < ovf_cap) {
                    ovf_idx[pos] = static_cast<uint32_t>(base + k);
                    ovf_val[pos] = x;
                }
                u[k] = 0u;
            } else {
                int32_t q = __float2int_rn(x * INT24_Q_SCALE_F);
                q = max(-8388607, min(8388607, q));
                u[k] = static_cast<uint32_t>(q) & 0xFFFFFFu;
            }
        }
        dst_w[g * 3 + 0] = u[0] | (u[1] << 24);
        dst_w[g * 3 + 1] = (u[1] >> 8) | (u[2] << 16);
        dst_w[g * 3 + 2] = (u[2] >> 16) | (u[3] << 8);
    }

    size_t tail = n4 << 2;
    if (blockIdx.x == 0 && threadIdx.x < (n - tail)) {
        size_t i = tail + threadIdx.x;
        float x = src[i];
        if (!isfinite(x) || fabsf(x) > INT24_RANGE_F) {
            uint32_t pos = atomicAdd(ovf_count, 1u);
            if (pos < ovf_cap) {
                ovf_idx[pos] = static_cast<uint32_t>(i);
                ovf_val[pos] = x;
            }
            store_i24_dev(dst3 + i * 3, 0);
        } else {
            store_i24_dev(dst3 + i * 3, __float2int_rn(x * INT24_Q_SCALE_F));
        }
    }
}

// -----------------------------------------------------------------------------
// Engine 1: Stacked-K 3-Slice Ozaki cublasGemmEx + 2-Pass Softmax + U_FP32_SGEMM
// -----------------------------------------------------------------------------
__global__ void init_ozaki_stats_kernel(OzakiStats* out) {
    out->max_q_norm = 0.0;
    out->max_p_norm = 0.0;
    out->max_q_rem = 0.0;
    out->max_p_rem = 0.0;
    out->max_q1_norm = 0.0;
    out->max_q2_norm = 0.0;
    out->max_p1_norm = 0.0;
    out->max_p2_norm = 0.0;
    out->max_abs_p = 0.0;
    out->all_finite = 1;
    out->pad = 0;
}

// Also writes P_f32 and Ph_raw with padded row stride D_pad (multiple of 8) for Split-U & SGEMM.
__global__ void prepare_ozaki_stacked_kernel(
    const double* __restrict__ Q,
    const double* __restrict__ P,
    int N,
    int N_pad,
    int D,
    int D_pad,
    double S_max,
    half* __restrict__ Q5,
    half* __restrict__ P5,
    half* __restrict__ Ph_raw,
    float* __restrict__ P_f32,
    double* __restrict__ sq,
    double* __restrict__ sp,
    OzakiStats* __restrict__ stats) {
    const int wid_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid_global >= N + N_pad) return;

    const bool is_p = (wid_global >= N);
    const int row = is_p ? (wid_global - N) : wid_global;
    const int stride5 = 5 * D_pad;
    half* dst = (is_p ? P5 : Q5) + static_cast<size_t>(row) * stride5;
    double* os = is_p ? sp : sq;
    const half z = __float2half(0.0f);

    if (row >= N) {
        for (int d = lane; d < stride5; d += 32) dst[d] = z;
        for (int d = lane; d < D_pad; d += 32) {
            P_f32[static_cast<size_t>(row) * D_pad + d] = 0.0f;
            Ph_raw[static_cast<size_t>(row) * D_pad + d] = z;
        }
        if (lane == 0) os[row] = 0.0;
        return;
    }

    const double* src = (is_p ? P : Q) + static_cast<size_t>(row) * D;
    double lmax = 0.0;
    double lnorm2 = 0.0;
    int lfin = 1;
    for (int d = lane; d < D; d += 32) {
        double v = src[d];
        if (is_p) {
            float vf = static_cast<float>(v);
            P_f32[static_cast<size_t>(row) * D_pad + d] = vf;
            Ph_raw[static_cast<size_t>(row) * D_pad + d] = __float2half(vf);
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
            P_f32[static_cast<size_t>(row) * D_pad + d] = 0.0f;
            Ph_raw[static_cast<size_t>(row) * D_pad + d] = z;
        }
    }
    lmax = warp_reduce_max(lmax);
    lnorm2 = warp_reduce_sum(lnorm2);
    lfin = __all_sync(0xffffffffu, lfin);

    if (!lfin || lmax == 0.0) {
        for (int d = lane; d < stride5; d += 32) dst[d] = z;
        if (lane == 0) {
            os[row] = 0.0;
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
            double v = src[d] * inv_lmax;
            double r0 = v * S_max;
            double s0 = rint(r0);
            double r1 = (r0 - s0) * twoS;
            double s1 = rint(r1);
            double r2 = (r1 - s1) * twoS;
            double s2 = rint(r2);
            double rem = (r2 - s2) * invS_2S2;

            if (!is_p) {
                half h0 = __float2half(static_cast<float>(s0));
                half h1 = __float2half(static_cast<float>(s1));
                half h2 = __float2half(static_cast<float>(s2));
                dst[0 * D_pad + d] = h0;
                dst[1 * D_pad + d] = h1;
                dst[2 * D_pad + d] = h0;
                dst[3 * D_pad + d] = h1;
                dst[4 * D_pad + d] = h2;
            } else {
                half h0 = __float2half(static_cast<float>(s0));
                half h1 = __float2half(static_cast<float>(s1));
                dst[0 * D_pad + d] = h1;
                dst[1 * D_pad + d] = h0;
                dst[2 * D_pad + d] = __float2half(static_cast<float>(s2 * inv2S));
                dst[3 * D_pad + d] = __float2half(static_cast<float>(s1 * inv2S));
                dst[4 * D_pad + d] = __float2half(static_cast<float>(s0 * inv2S));
            }

            lrem2 += rem * rem;
            double t1 = s1 * invS_2S;
            double t2 = s2 * invS_2S2;
            l1_2 += t1 * t1;
            l2_2 += t2 * t2;
        } else {
            dst[0 * D_pad + d] = z;
            dst[1 * D_pad + d] = z;
            dst[2 * D_pad + d] = z;
            dst[3 * D_pad + d] = z;
            dst[4 * D_pad + d] = z;
        }
    }
    lrem2 = warp_reduce_sum(lrem2);
    l1_2 = warp_reduce_sum(l1_2);
    l2_2 = warp_reduce_sum(l2_2);

    if (lane == 0) {
        os[row] = lmax;
        double rn = sqrt(lnorm2);
        double rr = lmax * sqrt(lrem2);
        double r1n = lmax * sqrt(l1_2);
        double r2n = lmax * sqrt(l2_2);
        if (is_p) {
            atomicMaxDoublePos(&stats->max_abs_p, lmax);
            atomicMaxDoublePos(&stats->max_p_norm, rn);
            atomicMaxDoublePos(&stats->max_p_rem, rr);
            atomicMaxDoublePos(&stats->max_p1_norm, r1n);
            atomicMaxDoublePos(&stats->max_p2_norm, r2n);
        } else {
            atomicMaxDoublePos(&stats->max_q_norm, rn);
            atomicMaxDoublePos(&stats->max_q_rem, rr);
            atomicMaxDoublePos(&stats->max_q1_norm, r1n);
            atomicMaxDoublePos(&stats->max_q2_norm, r2n);
        }
    }
}

// Fast 2-pass vectorized fused softmax overwriting S_hi in-place with unnormalized float A_f32!
__global__ void ozaki_softmax_f32_kernel(
    float* __restrict__ S_hi_A,
    const float* __restrict__ S_lo,
    const double* __restrict__ sq,
    const double* __restrict__ sp,
    double* __restrict__ row_sum_out,
    int row0,
    int bs,
    int N,
    int N_pad,
    double S_max,
    double exact_margin) {
    const int r = blockIdx.x;
    if (r >= bs) return;

    const double inv2S = 1.0 / (2.0 * S_max);
    const double sq_invS2 = sq[row0 + r] / (S_max * S_max);
    const size_t row_off = static_cast<size_t>(r) * N_pad;
    float* hi_row = S_hi_A + row_off;
    const float* lo_row = S_lo + row_off;

    // Pass 1: max over S_hi only (vectorized float4)
    double lmax = -INFINITY;
    const int vec_n = N >> 2;
    float4* hi_v = reinterpret_cast<float4*>(hi_row);
    for (int jv = threadIdx.x; jv < vec_n; jv += blockDim.x) {
        int j = jv << 2;
        float4 h = hi_v[jv];
        lmax = fmax(lmax, static_cast<double>(h.x) * (sq_invS2 * sp[j + 0]));
        lmax = fmax(lmax, static_cast<double>(h.y) * (sq_invS2 * sp[j + 1]));
        lmax = fmax(lmax, static_cast<double>(h.z) * (sq_invS2 * sp[j + 2]));
        lmax = fmax(lmax, static_cast<double>(h.w) * (sq_invS2 * sp[j + 3]));
    }
    for (int j = (vec_n << 2) + threadIdx.x; j < N; j += blockDim.x) {
        lmax = fmax(lmax, static_cast<double>(hi_row[j]) * (sq_invS2 * sp[j]));
    }

    lmax = warp_reduce_max(lmax);
    __shared__ double smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) smem[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? smem[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();

    // FP32 exponent range is [-88, +88], so shift = m_hi is completely safe (cap shift delta cleanly).
    const double shift = smem[0] + fmax(0.0, fmin(exact_margin - 4.0, 16.0));

    // Pass 2: reconstruct exact S, expf, overwrite S_hi in-place via float4, accumulate row_sum in FP64
    double lsum = 0.0;
    const float4* lo_v = reinterpret_cast<const float4*>(lo_row);

    for (int jv = threadIdx.x; jv < vec_n; jv += blockDim.x) {
        int j = jv << 2;
        float4 h = hi_v[jv];
        float4 l = lo_v[jv];
        float d0 = static_cast<float>((static_cast<double>(h.x) + static_cast<double>(l.x) * inv2S) * (sq_invS2 * sp[j + 0]) - shift);
        float d1 = static_cast<float>((static_cast<double>(h.y) + static_cast<double>(l.y) * inv2S) * (sq_invS2 * sp[j + 1]) - shift);
        float d2 = static_cast<float>((static_cast<double>(h.z) + static_cast<double>(l.z) * inv2S) * (sq_invS2 * sp[j + 2]) - shift);
        float d3 = static_cast<float>((static_cast<double>(h.w) + static_cast<double>(l.w) * inv2S) * (sq_invS2 * sp[j + 3]) - shift);

        float4 q;
        q.x = (d0 < -88.0f) ? 0.0f : expf(d0);
        q.y = (d1 < -88.0f) ? 0.0f : expf(d1);
        q.z = (d2 < -88.0f) ? 0.0f : expf(d2);
        q.w = (d3 < -88.0f) ? 0.0f : expf(d3);

        lsum += static_cast<double>(q.x) + static_cast<double>(q.y) +
                static_cast<double>(q.z) + static_cast<double>(q.w);
        hi_v[jv] = q;
    }
    for (int j = (vec_n << 2) + threadIdx.x; j < N_pad; j += blockDim.x) {
        if (j < N) {
            float d = static_cast<float>((static_cast<double>(hi_row[j]) + static_cast<double>(lo_row[j]) * inv2S) * (sq_invS2 * sp[j]) - shift);
            float q = (d < -88.0f) ? 0.0f : expf(d);
            lsum += static_cast<double>(q);
            hi_row[j] = q;
        } else {
            hi_row[j] = 0.0f;
        }
    }

    lsum = warp_reduce_sum(lsum);
    if (lane == 0) smem[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? smem[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) row_sum_out[r] = v;
    }
}

__global__ void ozaki_finalize_energy_f32_kernel(
    const float* __restrict__ U_f32,
    const double* __restrict__ row_sum,
    double* __restrict__ energy,
    int bs,
    int D) {
    const int r = blockIdx.x;
    if (r >= bs) return;
    double rs = row_sum[r];
    double inv_rs = (rs > 0.0) ? (1.0 / rs) : 0.0;

    const float* urow = U_f32 + static_cast<size_t>(r) * D;
    double acc = 0.0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        double u = static_cast<double>(urow[d]) * inv_rs;
        acc += u * u;
    }
    acc = warp_reduce_sum(acc);
    __shared__ double smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? smem[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) energy[r] = v;
    }
}

// Split-U softmax: keeps S_hi/S_lo intact, writes FP16 tail weights to A_tail_h and sparse top entries!
__global__ void ozaki_split_softmax_kernel(
    const float* __restrict__ S_hi,
    const float* __restrict__ S_lo,
    const double* __restrict__ sq,
    const double* __restrict__ sp,
    int row0,
    int bs,
    int N,
    int N_pad,
    double S_max,
    double exact_margin,
    float thr_u,
    half* __restrict__ A_tail_h,
    TopEntry* __restrict__ top_entries,
    uint32_t* __restrict__ top_cnt,
    double* __restrict__ row_sum_out,
    int* __restrict__ ovf_flag) {
    const int r = blockIdx.x;
    if (r >= bs) return;

    const double inv2S = 1.0 / (2.0 * S_max);
    const double sq_invS2 = sq[row0 + r] / (S_max * S_max);
    const size_t row_off = static_cast<size_t>(r) * N_pad;
    const float* hi_row = S_hi + row_off;
    const float* lo_row = S_lo + row_off;
    half* out_row = A_tail_h + row_off;

    double lmax = -INFINITY;
    const int vec_n = N >> 2;
    const float4* hi_v = reinterpret_cast<const float4*>(hi_row);
    for (int jv = threadIdx.x; jv < vec_n; jv += blockDim.x) {
        int j = jv << 2;
        float4 h = hi_v[jv];
        lmax = fmax(lmax, static_cast<double>(h.x) * (sq_invS2 * sp[j + 0]));
        lmax = fmax(lmax, static_cast<double>(h.y) * (sq_invS2 * sp[j + 1]));
        lmax = fmax(lmax, static_cast<double>(h.z) * (sq_invS2 * sp[j + 2]));
        lmax = fmax(lmax, static_cast<double>(h.w) * (sq_invS2 * sp[j + 3]));
    }
    for (int j = (vec_n << 2) + threadIdx.x; j < N; j += blockDim.x) {
        lmax = fmax(lmax, static_cast<double>(hi_row[j]) * (sq_invS2 * sp[j]));
    }

    lmax = warp_reduce_max(lmax);
    __shared__ double smem[32];
    __shared__ uint32_t sh_cnt;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) smem[wid] = lmax;
    if (threadIdx.x == 0) sh_cnt = 0;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? smem[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();

    const double shift = smem[0] + fmax(0.0, fmin(exact_margin - 4.0, 16.0));
    const float drop_lim = -(thr_u + 16.0f);
    TopEntry* my_top = top_entries + static_cast<size_t>(r) * MAX_TOP_PER_ROW;
    double lsum_top = 0.0;
    double lsum_tail = 0.0;

    const float4* lo_v = reinterpret_cast<const float4*>(lo_row);
    uint2* out_v = reinterpret_cast<uint2*>(out_row);

    for (int jv = threadIdx.x; jv < vec_n; jv += blockDim.x) {
        int j = jv << 2;
        float4 h = hi_v[jv];
        float4 l = lo_v[jv];
        float hv[4] = {h.x, h.y, h.z, h.w};
        float lv[4] = {l.x, l.y, l.z, l.w};
        half ah[4];
        TopEntry hits[4];
        int nhit = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            double s = (static_cast<double>(hv[k]) + static_cast<double>(lv[k]) * inv2S) * (sq_invS2 * sp[j + k]);
            float d = static_cast<float>(s - shift);
            if (d >= -thr_u) {
                float w = expf(d);
                lsum_top += static_cast<double>(w);
                hits[nhit++] = {static_cast<uint32_t>(j + k), w};
                ah[k] = __float2half(0.0f);
            } else if (d < drop_lim) {
                ah[k] = __float2half(0.0f);
            } else {
                float a = __expf(d + thr_u);
                lsum_tail += static_cast<double>(a);
                ah[k] = __float2half(a);
            }
        }
        uint2 pk;
        half2 h01 = __halves2half2(ah[0], ah[1]);
        half2 h23 = __halves2half2(ah[2], ah[3]);
        pk.x = *reinterpret_cast<uint32_t*>(&h01);
        pk.y = *reinterpret_cast<uint32_t*>(&h23);
        out_v[jv] = pk;

        if (__any_sync(0xffffffffu, nhit > 0)) {
            int w_scan = nhit;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, w_scan, off);
                if (lane >= off) w_scan += n;
            }
            int w_tot = __shfl_sync(0xffffffffu, w_scan, 31);
            uint32_t w_base = 0;
            if (lane == 0) w_base = atomicAdd(&sh_cnt, static_cast<uint32_t>(w_tot));
            w_base = __shfl_sync(0xffffffffu, w_base, 0);
            uint32_t my_pos = w_base + static_cast<uint32_t>(w_scan - nhit);
            for (int k = 0; k < nhit; ++k) {
                if (my_pos + k < MAX_TOP_PER_ROW) my_top[my_pos + k] = hits[k];
                else atomicExch(ovf_flag, 1);
            }
        }
    }

    for (int j = (vec_n << 2) + threadIdx.x; j < N_pad; j += blockDim.x) {
        if (j < N) {
            double s = (static_cast<double>(hi_row[j]) + static_cast<double>(lo_row[j]) * inv2S) * (sq_invS2 * sp[j]);
            float d = static_cast<float>(s - shift);
            if (d >= -thr_u) {
                float w = expf(d);
                lsum_top += static_cast<double>(w);
                uint32_t p = atomicAdd(&sh_cnt, 1u);
                if (p < MAX_TOP_PER_ROW) my_top[p] = {static_cast<uint32_t>(j), w};
                else atomicExch(ovf_flag, 1);
                out_row[j] = __float2half(0.0f);
            } else if (d < drop_lim) {
                out_row[j] = __float2half(0.0f);
            } else {
                float a = __expf(d + thr_u);
                lsum_tail += static_cast<double>(a);
                out_row[j] = __float2half(a);
            }
        } else {
            out_row[j] = __float2half(0.0f);
        }
    }

    double lsum = lsum_top + lsum_tail * exp(-static_cast<double>(thr_u));
    lsum = warp_reduce_sum(lsum);
    if (lane == 0) smem[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? smem[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            row_sum_out[r] = v;
            top_cnt[r] = min(sh_cnt, static_cast<uint32_t>(MAX_TOP_PER_ROW));
        }
    }
}

// 1 warp per row, handles D <= 256 with float4 P_f32 loads (ld = D_pad, multiple of 8 -> 16B aligned).
__global__ void sparse_u_top_f4_kernel(
    const float* __restrict__ P_f32,
    const float* __restrict__ U_tail,
    const TopEntry* __restrict__ top_entries,
    const uint32_t* __restrict__ top_cnt,
    const double* __restrict__ row_sum,
    double tail_scale,
    double* __restrict__ energy,
    int bs,
    int D,
    int D_pad) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= bs) return;

    const uint32_t cnt = top_cnt[r];
    const TopEntry* my_top = top_entries + static_cast<size_t>(r) * MAX_TOP_PER_ROW;
    float4 u0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 u1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool has0 = (lane * 4 < D_pad);
    const bool has1 = (D_pad > 128) && ((lane + 32) * 4 < D_pad);

    for (uint32_t base = 0; base < cnt; base += 32) {
        uint32_t rem = min(32u, cnt - base);
        uint32_t mc = (lane < rem) ? my_top[base + lane].col : 0u;
        float mw = (lane < rem) ? my_top[base + lane].weight : 0.0f;
        for (uint32_t k = 0; k < rem; ++k) {
            uint32_t col = __shfl_sync(0xffffffffu, mc, k);
            float w = __shfl_sync(0xffffffffu, mw, k);
            const float4* p4 = reinterpret_cast<const float4*>(P_f32 + static_cast<size_t>(col) * D_pad);
            if (has0) {
                float4 pv = __ldg(p4 + lane);
                u0.x = fmaf(w, pv.x, u0.x);
                u0.y = fmaf(w, pv.y, u0.y);
                u0.z = fmaf(w, pv.z, u0.z);
                u0.w = fmaf(w, pv.w, u0.w);
            }
            if (has1) {
                float4 pv = __ldg(p4 + lane + 32);
                u1.x = fmaf(w, pv.x, u1.x);
                u1.y = fmaf(w, pv.y, u1.y);
                u1.z = fmaf(w, pv.z, u1.z);
                u1.w = fmaf(w, pv.w, u1.w);
            }
        }
    }

    const double rs = row_sum[r];
    const double inv_rs = (rs > 0.0) ? (1.0 / rs) : 0.0;
    const float4* ut4 = reinterpret_cast<const float4*>(U_tail + static_cast<size_t>(r) * D_pad);
    double acc = 0.0;
    if (has0) {
        float4 ut = ut4[lane];
        int d0 = lane * 4;
        if (d0 + 0 < D) { double v = (static_cast<double>(u0.x) + static_cast<double>(ut.x) * tail_scale) * inv_rs; acc += v * v; }
        if (d0 + 1 < D) { double v = (static_cast<double>(u0.y) + static_cast<double>(ut.y) * tail_scale) * inv_rs; acc += v * v; }
        if (d0 + 2 < D) { double v = (static_cast<double>(u0.z) + static_cast<double>(ut.z) * tail_scale) * inv_rs; acc += v * v; }
        if (d0 + 3 < D) { double v = (static_cast<double>(u0.w) + static_cast<double>(ut.w) * tail_scale) * inv_rs; acc += v * v; }
    }
    if (has1) {
        float4 ut = ut4[lane + 32];
        int d0 = (lane + 32) * 4;
        if (d0 + 0 < D) { double v = (static_cast<double>(u1.x) + static_cast<double>(ut.x) * tail_scale) * inv_rs; acc += v * v; }
        if (d0 + 1 < D) { double v = (static_cast<double>(u1.y) + static_cast<double>(ut.y) * tail_scale) * inv_rs; acc += v * v; }
        if (d0 + 2 < D) { double v = (static_cast<double>(u1.z) + static_cast<double>(ut.z) * tail_scale) * inv_rs; acc += v * v; }
        if (d0 + 3 < D) { double v = (static_cast<double>(u1.w) + static_cast<double>(ut.w) * tail_scale) * inv_rs; acc += v * v; }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) energy[r] = acc;
}

// -----------------------------------------------------------------------------
// Engine 2: Exact FP64 Row-Softmax and Row Squared-Norm + Stats
// -----------------------------------------------------------------------------
__global__ void row_softmax_f64_kernel(double* __restrict__ S, int rows, int N) {
    int r = blockIdx.x;
    if (r >= rows) return;
    double* row = S + static_cast<size_t>(r) * N;

    double local_max = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        local_max = fmax(local_max, row[j]);
    }
    local_max = warp_reduce_max(local_max);

    __shared__ double smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();

    if (wid == 0) {
        double v = (lane < nwarps) ? smem[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    double row_max = smem[0];

    double local_sum = 0.0;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        double e = exp(row[j] - row_max);
        row[j] = e;
        local_sum += e;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[wid] = local_sum;
    __syncthreads();

    if (wid == 0) {
        double v = (lane < nwarps) ? smem[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = 1.0 / v;
    }
    __syncthreads();
    double inv_denom = smem[0];

    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        row[j] *= inv_denom;
    }
}

__global__ void row_sum_sq_f64_kernel(
    const double* __restrict__ U,
    double* __restrict__ energy,
    int rows,
    int D) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const double* row = U + static_cast<size_t>(r) * D;
    double acc = 0.0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        double v = row[d];
        acc += v * v;
    }
    acc = warp_reduce_sum(acc);
    __shared__ double smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? smem[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) energy[r] = v;
    }
}

__global__ void compute_attn_stats_kernel(
    const double* __restrict__ P,
    size_t p_elems,
    const double* __restrict__ energy,
    int N,
    AttnStats* __restrict__ out) {
    double lmax_p = 0.0;
    int lfin = 1;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         i < p_elems;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        double v = P[i];
        if (!isfinite(v)) {
            lfin = 0;
        } else {
            lmax_p = fmax(lmax_p, fabs(v));
        }
    }
    double lmax_e = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < N;
         i += gridDim.x * blockDim.x) {
        double v = energy[i];
        if (!isfinite(v)) {
            lfin = 0;
        } else {
            lmax_e = fmax(lmax_e, fabs(v));
        }
    }
    lmax_p = warp_reduce_max(lmax_p);
    lmax_e = warp_reduce_max(lmax_e);
    lfin = __all_sync(0xffffffffu, lfin);

    __shared__ double sm_p[32];
    __shared__ double sm_e[32];
    __shared__ int sm_f[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) {
        sm_p[wid] = lmax_p;
        sm_e[wid] = lmax_e;
        sm_f[wid] = lfin;
    }
    __syncthreads();
    if (wid == 0) {
        double vp = (lane < nwarps) ? sm_p[lane] : 0.0;
        double ve = (lane < nwarps) ? sm_e[lane] : 0.0;
        int vf = (lane < nwarps) ? sm_f[lane] : 1;
        vp = warp_reduce_max(vp);
        ve = warp_reduce_max(ve);
        vf = __all_sync(0xffffffffu, vf);
        if (lane == 0) {
            if (vp > 0.0) atomicMaxDoublePos(&out->max_abs_p, vp);
            if (ve > 0.0) atomicMaxDoublePos(&out->max_energy, ve);
            if (!vf) atomicAnd(&out->all_finite, 0);
        }
    }
}

__global__ void init_attn_stats_kernel(AttnStats* out) {
    out->max_abs_p = 0.0;
    out->max_energy = 0.0;
    out->all_finite = 1;
    out->pad = 0;
}

// -----------------------------------------------------------------------------
// Phase 2: Hotspot-Immune FP64 Scatter-Add
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint64_t hash_key(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

__device__ __forceinline__ void ht_insert_global(
    uint64_t* __restrict__ keys,
    double* __restrict__ vals,
    size_t mask,
    uint64_t key,
    double val) {
    size_t slot = static_cast<size_t>(hash_key(key)) & mask;
    while (true) {
        unsigned long long old = atomicCAS(
            reinterpret_cast<unsigned long long*>(&keys[slot]),
            static_cast<unsigned long long>(EMPTY_KEY),
            static_cast<unsigned long long>(key));
        if (old == static_cast<unsigned long long>(EMPTY_KEY) ||
            old == static_cast<unsigned long long>(key)) {
            atomicAdd(&vals[slot], val);
            return;
        }
        slot = (slot + 1) & mask;
    }
}

__global__ void scatter_add_to_ht_kernel(
    const double* __restrict__ energy,
    const int64_t* __restrict__ coords,
    int N,
    int W,
    uint64_t* __restrict__ g_keys,
    double* __restrict__ g_vals,
    size_t g_mask) {
    __shared__ uint64_t sh_keys[SH_HT_CAP];
    __shared__ double sh_vals[SH_HT_CAP];

    for (int s = threadIdx.x; s < SH_HT_CAP; s += blockDim.x) {
        sh_keys[s] = EMPTY_KEY;
        sh_vals[s] = 0.0;
    }
    __syncthreads();

    const int64_t W64 = static_cast<int64_t>(W);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < N;
         i += gridDim.x * blockDim.x) {
        int64_t r = coords[2 * static_cast<size_t>(i)];
        int64_t c = coords[2 * static_cast<size_t>(i) + 1];
        uint64_t idx = static_cast<uint64_t>(r * W64 + c);
        double val = energy[i];

        unsigned mask = __activemask();
        unsigned peers = __match_any_sync(mask, static_cast<unsigned long long>(idx));
        int lane = threadIdx.x & 31;
        int leader = __ffs(peers) - 1;
        double sum = val;
        unsigned rem = peers & ~(1u << leader);
        while (rem) {
            int src = __ffs(rem) - 1;
            rem &= (rem - 1);
            double other = __shfl_sync(peers, val, src);
            if (lane == leader) sum += other;
        }

        if (lane == leader) {
            int slot = static_cast<int>(hash_key(idx) & (SH_HT_CAP - 1));
            bool inserted = false;
            #pragma unroll 4
            for (int probe = 0; probe < 32; ++probe) {
                unsigned long long old = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&sh_keys[slot]),
                    static_cast<unsigned long long>(EMPTY_KEY),
                    static_cast<unsigned long long>(idx));
                if (old == static_cast<unsigned long long>(EMPTY_KEY) ||
                    old == static_cast<unsigned long long>(idx)) {
                    atomicAdd(&sh_vals[slot], sum);
                    inserted = true;
                    break;
                }
                slot = (slot + 1) & (SH_HT_CAP - 1);
            }
            if (!inserted) {
                ht_insert_global(g_keys, g_vals, g_mask, idx, sum);
            }
        }
    }
    __syncthreads();

    for (int s = threadIdx.x; s < SH_HT_CAP; s += blockDim.x) {
        uint64_t k = sh_keys[s];
        if (k != EMPTY_KEY) {
            ht_insert_global(g_keys, g_vals, g_mask, k, sh_vals[s]);
        }
    }
}

__global__ void apply_ht_to_grid32_kernel(
    float* __restrict__ grid32,
    uint64_t* __restrict__ g_keys,
    double* __restrict__ g_vals,
    size_t g_cap) {
    for (size_t s = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         s < g_cap;
         s += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint64_t k = g_keys[s];
        if (k != EMPTY_KEY) {
            double v = g_vals[s];
            grid32[k] = static_cast<float>(static_cast<double>(grid32[k]) + v);
            g_keys[s] = EMPTY_KEY;
            g_vals[s] = 0.0;
        }
    }
}

__global__ void scatter_add_grid64_kernel(
    double* __restrict__ grid64,
    const double* __restrict__ energy,
    const int64_t* __restrict__ coords,
    int N,
    int W) {
    __shared__ uint64_t sh_keys[SH_HT_CAP];
    __shared__ double sh_vals[SH_HT_CAP];

    for (int s = threadIdx.x; s < SH_HT_CAP; s += blockDim.x) {
        sh_keys[s] = EMPTY_KEY;
        sh_vals[s] = 0.0;
    }
    __syncthreads();

    const int64_t W64 = static_cast<int64_t>(W);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < N;
         i += gridDim.x * blockDim.x) {
        int64_t r = coords[2 * static_cast<size_t>(i)];
        int64_t c = coords[2 * static_cast<size_t>(i) + 1];
        uint64_t idx = static_cast<uint64_t>(r * W64 + c);
        double val = energy[i];

        unsigned mask = __activemask();
        unsigned peers = __match_any_sync(mask, static_cast<unsigned long long>(idx));
        int lane = threadIdx.x & 31;
        int leader = __ffs(peers) - 1;
        double sum = val;
        unsigned rem = peers & ~(1u << leader);
        while (rem) {
            int src = __ffs(rem) - 1;
            rem &= (rem - 1);
            double other = __shfl_sync(peers, val, src);
            if (lane == leader) sum += other;
        }

        if (lane == leader) {
            int slot = static_cast<int>(hash_key(idx) & (SH_HT_CAP - 1));
            bool inserted = false;
            #pragma unroll 4
            for (int probe = 0; probe < 32; ++probe) {
                unsigned long long old = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&sh_keys[slot]),
                    static_cast<unsigned long long>(EMPTY_KEY),
                    static_cast<unsigned long long>(idx));
                if (old == static_cast<unsigned long long>(EMPTY_KEY) ||
                    old == static_cast<unsigned long long>(idx)) {
                    atomicAdd(&sh_vals[slot], sum);
                    inserted = true;
                    break;
                }
                slot = (slot + 1) & (SH_HT_CAP - 1);
            }
            if (!inserted) {
                atomicAdd(&grid64[idx], sum);
            }
        }
    }
    __syncthreads();

    for (int s = threadIdx.x; s < SH_HT_CAP; s += blockDim.x) {
        uint64_t k = sh_keys[s];
        if (k != EMPTY_KEY) {
            atomicAdd(&grid64[k], sh_vals[s]);
        }
    }
}

__global__ void init_ht_kernel(uint64_t* keys, double* vals, size_t cap) {
    for (size_t s = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         s < cap;
         s += static_cast<size_t>(gridDim.x) * blockDim.x) {
        keys[s] = EMPTY_KEY;
        vals[s] = 0.0;
    }
}

// -----------------------------------------------------------------------------
// Phase 3: 2D Temporal-Blocked Periodic 5-Point Stencil
// -----------------------------------------------------------------------------
__device__ __forceinline__ int wrap_idx(int x, int n) {
    int m = x % n;
    return m < 0 ? m + n : m;
}

__device__ __noinline__ float cold_g_f32(float c) {
    float ax = fabsf(c);
    float e = (ax >= 9.0f) ? 0.0f : __expf(-2.0f * ax);
    float th = copysignf((1.0f - e) / (1.0f + e), c);
    float sn = (ax <= 6.2831853f) ? __sinf(c) : sinf(c);
    return fmaf(-0.1f, th, 0.05f * sn);
}

// Register-sliding 2D temporal-blocked stencil: TW = BW + 2*K == 128 == blockDim.x (zero tail divergence!).
template <int BH, int BW, int K, int BY>
__global__ void stencil_tb_f32_reg_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int H,
    int W,
    float a,
    float c0p,
    float c1p,
    float c2p,
    float c3p,
    float c4p,
    float c5p,
    float dt_f) {
    constexpr int TH = BH + 2 * K;
    constexpr int TW = BW + 2 * K;
    __shared__ float smem[2][TH][TW];

    const int r0 = blockIdx.y * BH;
    const int c0 = blockIdx.x * BW;
    const int tx = threadIdx.x;  // 0..TW-1 (128)
    const int ty = threadIdx.y;  // 0..BY-1 (4)

    const bool interior = (r0 >= K) && (r0 + BH + K <= H) && (c0 >= K) && (c0 + BW + K <= W);
    if (interior) {
        for (int lr = ty; lr < TH; lr += BY) {
            smem[0][lr][tx] = in[static_cast<size_t>(r0 - K + lr) * W + (c0 - K + tx)];
        }
    } else {
        int gc = wrap_idx(c0 - K + tx, W);
        for (int lr = ty; lr < TH; lr += BY) {
            int gr = wrap_idx(r0 - K + lr, H);
            smem[0][lr][tx] = in[static_cast<size_t>(gr) * W + gc];
        }
    }
    __syncthreads();

    const float c0_m4a = c0p - 4.0f * a;
    #pragma unroll
    for (int s = 1; s <= K; ++s) {
        const int cur_b = (s - 1) & 1;
        const int nxt_b = s & 1;
        if (tx >= s && tx < TW - s) {
            constexpr int ROWS_PER_T = (TH + BY - 1) / BY;
            int rs = s + ty * ROWS_PER_T;
            int re = min(TH - s, rs + ROWS_PER_T);
            if (rs < re) {
                float up = smem[cur_b][rs - 1][tx];
                float c = smem[cur_b][rs][tx];
                #pragma unroll 4
                for (int lr = rs; lr < re; ++lr) {
                    float dn = smem[cur_b][lr + 1][tx];
                    float nbr = up + dn + smem[cur_b][lr][tx - 1] + smem[cur_b][lr][tx + 1];
                    float res;
                    if (fabsf(c) <= 1.0f) {
                        float x2 = c * c;
                        float p = fmaf(x2, c5p, c4p);
                        p = fmaf(x2, p, c3p);
                        p = fmaf(x2, p, c2p);
                        p = fmaf(x2, p, c1p);
                        p = fmaf(x2, p, c0_m4a);
                        res = c + fmaf(a, nbr, c * p);
                    } else {
                        res = c + fmaf(a, nbr - 4.0f * c, dt_f * cold_g_f32(c));
                    }
                    smem[nxt_b][lr][tx] = res;
                    up = c;
                    c = dn;
                }
            }
        }
        __syncthreads();
    }

    const int final_buf = K & 1;
    if (tx >= K && tx < K + BW) {
        int gc = c0 + (tx - K);
        if (gc < W) {
            for (int dr = ty; dr < BH; dr += BY) {
                int gr = r0 + dr;
                if (gr < H) {
                    out[static_cast<size_t>(gr) * W + gc] = smem[final_buf][K + dr][tx];
                }
            }
        }
    }
}

template <int BH, int BW, int K>
__global__ void stencil_tb_f64_kernel(
    const double* __restrict__ in,
    double* __restrict__ out,
    int H,
    int W,
    double a,
    double c1,
    double c2) {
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
            int gr = wrap_idx(r0 - K + lr, H);
            int gc = wrap_idx(c0 - K + lc, W);
            smem[0][lr][lc] = in[static_cast<size_t>(gr) * W + gc];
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
    if (r0 + BH <= H && c0 + BW <= W) {
        for (int idx = tid; idx < n_out; idx += nthreads) {
            int dr = idx / BW;
            int dc = idx - dr * BW;
            out[static_cast<size_t>(r0 + dr) * W + (c0 + dc)] = smem[final_buf][K + dr][K + dc];
        }
    } else {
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
}

void launch_stencil_f32(float* d0, float* d1, int H, int W, int steps, double dt, cudaStream_t stream, float*& out_ptr) {
    const float a = static_cast<float>(0.2 * dt);
    const float dt_f = static_cast<float>(dt);
    const float c0p = static_cast<float>(dt * -4.999994114e-02);
    const float c1p = static_cast<float>(dt *  2.499561757e-02);
    const float c2p = static_cast<float>(dt * -1.286405418e-02);
    const float c3p = static_cast<float>(dt *  5.148678087e-03);
    const float c4p = static_cast<float>(dt * -1.671947772e-03);
    const float c5p = static_cast<float>(dt *  3.058216826e-04);

    dim3 block(128, 4);
    float* cur = d0;
    float* nxt = d1;
    int rem = steps;
    while (rem > 0) {
        if (rem >= 8) {
            constexpr int BH = 32, BW = 112;
            dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
            stencil_tb_f32_reg_kernel<BH, BW, 8, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, a, c0p, c1p, c2p, c3p, c4p, c5p, dt_f);
            rem -= 8;
        } else if (rem >= 6) {
            constexpr int BH = 32, BW = 116;
            dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
            stencil_tb_f32_reg_kernel<BH, BW, 6, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, a, c0p, c1p, c2p, c3p, c4p, c5p, dt_f);
            rem -= 6;
        } else if (rem >= 4) {
            constexpr int BH = 32, BW = 120;
            dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
            stencil_tb_f32_reg_kernel<BH, BW, 4, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, a, c0p, c1p, c2p, c3p, c4p, c5p, dt_f);
            rem -= 4;
        } else if (rem >= 2) {
            constexpr int BH = 32, BW = 124;
            dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
            stencil_tb_f32_reg_kernel<BH, BW, 2, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, a, c0p, c1p, c2p, c3p, c4p, c5p, dt_f);
            rem -= 2;
        } else {
            constexpr int BH = 32, BW = 126;
            dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
            stencil_tb_f32_reg_kernel<BH, BW, 1, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, a, c0p, c1p, c2p, c3p, c4p, c5p, dt_f);
            rem -= 1;
        }
        std::swap(cur, nxt);
    }
    out_ptr = cur;
}

void launch_stencil_f64(double* d0, double* d1, int H, int W, int steps, double dt, cudaStream_t stream, double*& out_ptr) {
    const double a = 0.2 * dt;
    const double c1 = -0.1 * dt;
    const double c2 = 0.05 * dt;

    constexpr int BH = 16;
    constexpr int BW = 32;
    dim3 block(256);
    dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);

    double* cur = d0;
    double* nxt = d1;
    int rem = steps;
    while (rem > 0) {
        if (rem >= 4) {
            stencil_tb_f64_kernel<BH, BW, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, a, c1, c2);
            rem -= 4;
        } else if (rem >= 2) {
            stencil_tb_f64_kernel<BH, BW, 2><<<grid, block, 0, stream>>>(cur, nxt, H, W, a, c1, c2);
            rem -= 2;
        } else {
            stencil_tb_f64_kernel<BH, BW, 1><<<grid, block, 0, stream>>>(cur, nxt, H, W, a, c1, c2);
            rem -= 1;
        }
        std::swap(cur, nxt);
    }
    out_ptr = cur;
}

// -----------------------------------------------------------------------------
// Engine Dispatchers
// -----------------------------------------------------------------------------
int run_engine2_fp64_after_q(int N, int D) {
    const int B_strip = std::min(N, 2048);
    if (ensure_dev(g_ws.d_S_strip, g_ws.d_S_strip_cap, static_cast<size_t>(B_strip) * N) != 0) return -1;
    if (ensure_dev(g_ws.d_U_strip, g_ws.d_U_strip_cap, static_cast<size_t>(B_strip) * D) != 0) return -1;

    const double one = 1.0;
    const double zero = 0.0;

    for (int row0 = 0; row0 < N; row0 += B_strip) {
        int B = std::min(B_strip, N - row0);
        const double* Q_s = g_ws.d_Q + static_cast<size_t>(row0) * D;

        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, B, D,
            &one,
            g_ws.d_P, D,
            Q_s, D,
            &zero,
            g_ws.d_S_strip, N));

        int threads_sm = (N <= 256) ? 128 : 256;
        row_softmax_f64_kernel<<<B, threads_sm, 0, g_ws.stream_attn>>>(g_ws.d_S_strip, B, N);

        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, B, N,
            &one,
            g_ws.d_P, D,
            g_ws.d_S_strip, N,
            &zero,
            g_ws.d_U_strip, D));

        int threads_u = (D <= 64) ? 64 : ((D <= 128) ? 128 : 256);
        row_sum_sq_f64_kernel<<<B, threads_u, 0, g_ws.stream_attn>>>(
            g_ws.d_U_strip, g_ws.d_energy + row0, B, D);
    }
    return 0;
}

int launch_engine1_prep(int N, int D) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    const int B_strip = std::min(N, g_ws.oz_bstrip);
    const int S_max = std::min(512, static_cast<int>(std::floor(std::sqrt(16777216.0 / std::max(D, 1)))));

    if (ensure_dev(g_ws.d_Q5, g_ws.d_Q5_cap, static_cast<size_t>(N) * 5 * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_P5, g_ws.d_P5_cap, static_cast<size_t>(N_pad) * 5 * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_Ph_raw, g_ws.d_Ph_raw_cap, static_cast<size_t>(N_pad) * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_P_f32, g_ws.d_P_f32_cap, static_cast<size_t>(N_pad) * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_sq, g_ws.d_sq_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_sp, g_ws.d_sp_cap, static_cast<size_t>(N_pad)) != 0) return -1;

    const size_t strip_sn = static_cast<size_t>(B_strip) * N_pad;
    if (ensure_dev(g_ws.d_S_hi, g_ws.d_S_hi_cap, strip_sn) != 0) return -1;
    if (ensure_dev(g_ws.d_S_lo, g_ws.d_S_lo_cap, strip_sn) != 0) return -1;
    if (ensure_dev(g_ws.d_A_tail_h, g_ws.d_A_tail_h_cap, strip_sn) != 0) return -1;
    if (ensure_dev(g_ws.d_U_tail, g_ws.d_U_tail_cap, static_cast<size_t>(B_strip) * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_top_entries, g_ws.d_top_entries_cap, static_cast<size_t>(B_strip) * MAX_TOP_PER_ROW) != 0) return -1;
    if (ensure_dev(g_ws.d_top_cnt, g_ws.d_top_cnt_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_U_f32, g_ws.d_U_f32_cap, static_cast<size_t>(B_strip) * D) != 0) return -1;
    if (ensure_dev(g_ws.d_row_sum, g_ws.d_row_sum_cap, static_cast<size_t>(B_strip)) != 0) return -1;

    init_ozaki_stats_kernel<<<1, 1, 0, g_ws.stream_attn>>>(g_ws.d_oz_stats);
    const int warps_per_blk = 8;
    const int prep_blks = (N + N_pad + warps_per_blk - 1) / warps_per_blk;
    prepare_ozaki_stacked_kernel<<<prep_blks, warps_per_blk * 32, 0, g_ws.stream_attn>>>(
        g_ws.d_Q, g_ws.d_P, N, N_pad, D, D_pad, static_cast<double>(S_max),
        g_ws.d_Q5, g_ws.d_P5, g_ws.d_Ph_raw, g_ws.d_P_f32, g_ws.d_sq, g_ws.d_sp, g_ws.d_oz_stats);

    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_oz_stats, g_ws.d_oz_stats, sizeof(OzakiStats),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_oz_stats_done, g_ws.stream_attn));
    return 0;
}

int run_engine1_dense_u_strip(
    int row0, int bs, int N, int N_pad, int D, int D_pad,
    int S_max, double exact_margin, bool compute_S) {
    const float one = 1.0f;
    const float zero = 0.0f;
    const int K5 = 5 * D_pad;
    if (compute_S) {
        const half* Qr = g_ws.d_Q5 + static_cast<size_t>(row0) * K5;
        CUBLAS_CHECK(cublasGemmEx(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N_pad, bs, K5,
            &one,
            g_ws.d_P5, CUDA_R_16F, K5,
            Qr, CUDA_R_16F, K5,
            &zero,
            g_ws.d_S_lo, CUDA_R_32F, N_pad,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N_pad, bs, D_pad,
            &one,
            g_ws.d_P5 + D_pad, CUDA_R_16F, K5,
            Qr, CUDA_R_16F, K5,
            &zero,
            g_ws.d_S_hi, CUDA_R_32F, N_pad,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    ozaki_softmax_f32_kernel<<<bs, 256, 0, g_ws.stream_attn>>>(
        g_ws.d_S_hi, g_ws.d_S_lo,
        g_ws.d_sq, g_ws.d_sp, g_ws.d_row_sum,
        row0, bs, N, N_pad, static_cast<double>(S_max), exact_margin);

    // U_f32 = A_f32 @ P_f32 (P_f32 has padded row stride D_pad)
    CUBLAS_CHECK(cublasSgemm(
        g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        D, bs, N_pad,
        &one,
        g_ws.d_P_f32, D_pad,
        g_ws.d_S_hi, N_pad,
        &zero,
        g_ws.d_U_f32, D));

    int threads_u = (D <= 64) ? 64 : ((D <= 128) ? 128 : 256);
    ozaki_finalize_energy_f32_kernel<<<bs, threads_u, 0, g_ws.stream_attn>>>(
        g_ws.d_U_f32, g_ws.d_row_sum, g_ws.d_energy + row0, bs, D);
    return 0;
}

int run_engine1_dense_u_all(int N, int D, double exact_margin, bool reuse_single_strip_S) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    const int B_strip = std::min(N, g_ws.oz_bstrip);
    const int S_max = std::min(512, static_cast<int>(std::floor(std::sqrt(16777216.0 / std::max(D, 1)))));
    for (int row0 = 0; row0 < N; row0 += B_strip) {
        int bs = std::min(B_strip, N - row0);
        bool compute_S = !(reuse_single_strip_S && N <= B_strip);
        if (run_engine1_dense_u_strip(row0, bs, N, N_pad, D, D_pad, S_max, exact_margin, compute_S) != 0) {
            return -1;
        }
    }
    return 0;
}

int enqueue_attn_tail(int N, size_t p_elems, int steps) {
    if (steps > 0) {
        init_attn_stats_kernel<<<1, 1, 0, g_ws.stream_attn>>>(g_ws.d_stats);
        int sblocks = std::min(128, std::max(1, static_cast<int>((p_elems + 255) / 256)));
        compute_attn_stats_kernel<<<sblocks, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_P, p_elems, g_ws.d_energy, N, g_ws.d_stats);
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_stats, g_ws.d_stats, sizeof(AttnStats), cudaMemcpyDeviceToHost, g_ws.stream_attn));
        CUDA_CHECK(cudaEventRecord(g_ws.ev_stats_done, g_ws.stream_attn));
    }
    CUDA_CHECK(cudaEventRecord(g_ws.ev_attn_done, g_ws.stream_attn));
    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_energy_stage, g_ws.d_energy, static_cast<size_t>(N) * sizeof(double),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    return 0;
}

int finish_engine1_after_prep(
    int N, int D, int* used_engine, bool* used_split_u,
    double* out_exact_margin, double* out_err_bound, double* out_max_abs_p) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    const int B_strip = std::min(N, g_ws.oz_bstrip);
    const int S_max = std::min(512, static_cast<int>(std::floor(std::sqrt(16777216.0 / std::max(D, 1)))));

    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_oz_stats_done));

    const OzakiStats& st = *g_ws.h_oz_stats;
    double err_S_bound =
        st.max_q_rem * st.max_p_norm +
        st.max_q_norm * st.max_p_rem +
        st.max_q1_norm * st.max_p2_norm +
        st.max_q2_norm * st.max_p1_norm +
        st.max_q2_norm * st.max_p2_norm;
    *out_err_bound = err_S_bound;
    *out_max_abs_p = st.max_abs_p;
    *used_split_u = false;

    bool ok = st.all_finite && (st.max_abs_p <= 16.0) && (err_S_bound <= 1.5e-5);
    if (!ok && g_ws.force_engine != 1) {
        *used_engine = 2;
        return run_engine2_fp64_after_q(N, D);
    }

    *used_engine = 1;
    const double exact_margin = 1.05 * (st.max_q1_norm * st.max_p_norm + st.max_q_norm * st.max_p1_norm) + 0.05;
    *out_exact_margin = exact_margin;
    const double shift_delta = std::max(0.0, std::min(exact_margin - 4.0, 16.0));
    const bool use_split_u = (!g_ws.no_split_u) && (shift_delta <= 1.0);

    if (!use_split_u) {
        return run_engine1_dense_u_all(N, D, exact_margin, false);
    }

    *used_split_u = true;
    const float one = 1.0f;
    const float zero = 0.0f;
    const int K5 = 5 * D_pad;
    const double tail_scale = std::exp(-static_cast<double>(SPLIT_U_THR));
    CUDA_CHECK(cudaMemsetAsync(g_ws.d_top_ovf, 0, sizeof(int), g_ws.stream_attn));

    for (int row0 = 0; row0 < N; row0 += B_strip) {
        int bs = std::min(B_strip, N - row0);
        const half* Qr = g_ws.d_Q5 + static_cast<size_t>(row0) * K5;

        CUBLAS_CHECK(cublasGemmEx(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N_pad, bs, K5,
            &one,
            g_ws.d_P5, CUDA_R_16F, K5,
            Qr, CUDA_R_16F, K5,
            &zero,
            g_ws.d_S_lo, CUDA_R_32F, N_pad,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        CUBLAS_CHECK(cublasGemmEx(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N_pad, bs, D_pad,
            &one,
            g_ws.d_P5 + D_pad, CUDA_R_16F, K5,
            Qr, CUDA_R_16F, K5,
            &zero,
            g_ws.d_S_hi, CUDA_R_32F, N_pad,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        ozaki_split_softmax_kernel<<<bs, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_S_hi, g_ws.d_S_lo,
            g_ws.d_sq, g_ws.d_sp,
            row0, bs, N, N_pad, static_cast<double>(S_max), exact_margin,
            SPLIT_U_THR, g_ws.d_A_tail_h,
            g_ws.d_top_entries, g_ws.d_top_cnt, g_ws.d_row_sum, g_ws.d_top_ovf);

        CUBLAS_CHECK(cublasGemmEx(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D_pad, bs, N_pad,
            &one,
            g_ws.d_Ph_raw, CUDA_R_16F, D_pad,
            g_ws.d_A_tail_h, CUDA_R_16F, N_pad,
            &zero,
            g_ws.d_U_tail, CUDA_R_32F, D_pad,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        sparse_u_top_f4_kernel<<<(bs + 7) / 8, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_P_f32, g_ws.d_U_tail,
            g_ws.d_top_entries, g_ws.d_top_cnt, g_ws.d_row_sum,
            tail_scale, g_ws.d_energy + row0, bs, D, D_pad);
    }

    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_top_ovf, g_ws.d_top_ovf, sizeof(int),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_top_ovf, g_ws.stream_attn));
    return 0;
}

}  // namespace

extern "C" int lf_init() {
    if (g_ws.initialized) return 0;

    const char* prof = std::getenv("LF_PROFILE");
    if (prof && std::atoi(prof) > 0) g_ws.profile = 1;
    const char* fg64 = std::getenv("LF_FORCE_FP64_GRID");
    if (fg64 && std::atoi(fg64) > 0) g_ws.force_fp64_grid = 1;
    const char* feng = std::getenv("LF_FORCE_ENGINE");
    if (feng) g_ws.force_engine = std::atoi(feng);
    const char* bst = std::getenv("LF_OZ_BSTRIP");
    if (bst && std::atoi(bst) >= 256) g_ws.oz_bstrip = std::atoi(bst);
    const char* ni24 = std::getenv("LF_NO_INT24");
    if (ni24 && std::atoi(ni24) > 0) g_ws.no_int24 = 1;
    const char* npi = std::getenv("LF_NO_PI32");
    if (npi && std::atoi(npi) > 0) g_ws.no_pi32 = 1;
    const char* nsu = std::getenv("LF_NO_SPLIT_U");
    if (nsu && std::atoi(nsu) > 0) g_ws.no_split_u = 1;

    mallopt(M_MMAP_THRESHOLD, 128 * 1024 * 1024);
    mallopt(M_TRIM_THRESHOLD, 128 * 1024 * 1024);

    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_attn, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_grid, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_attn_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_stats_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_oz_stats_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_top_ovf, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_ovf_cnt, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_stage_h2d[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_stage_d2h[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_p_h2d[i], cudaEventDisableTiming));
    }

    CUBLAS_CHECK(cublasCreate(&g_ws.cublas));
    CUBLAS_CHECK(cublasSetStream(g_ws.cublas, g_ws.stream_attn));

    auto cfg_st = [](const void* fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    };
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_reg_kernel<32, 112, 8, 4>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_reg_kernel<32, 116, 6, 4>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_reg_kernel<32, 120, 4, 4>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_reg_kernel<32, 124, 2, 4>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_reg_kernel<32, 126, 1, 4>));

    g_ws.h_grid_stage_bytes = CHUNK_ELEMS * sizeof(double);
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_grid_stage[0], g_ws.h_grid_stage_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_grid_stage[1], g_ws.h_grid_stage_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_stats, sizeof(AttnStats), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_oz_stats, sizeof(OzakiStats), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_top_ovf, sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_ovf_count, sizeof(uint32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&g_ws.d_stats, sizeof(AttnStats)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_oz_stats, sizeof(OzakiStats)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_top_ovf, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_ovf_count, sizeof(uint32_t)));

    g_ws.d_ht_cap = 4096;
    CUDA_CHECK(cudaMalloc(&g_ws.d_ht_keys, g_ws.d_ht_cap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_ht_vals, g_ws.d_ht_cap * sizeof(double)));
    init_ht_kernel<<<16, 256, 0, g_ws.stream_grid>>>(g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap);
    CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_grid));

    g_ws.initialized = true;
    return 0;
}

extern "C" int lf_solve(
    const double* P,
    const double* M,
    const double* grid,
    const int64_t* coords,
    int N,
    int D,
    int H,
    int W,
    int steps,
    double dt,
    double* out_grid,
    double* out_energy) {
    if (!g_ws.initialized && lf_init() != 0) return -1;

    cudaEvent_t ev_t0 = nullptr, ev_t1 = nullptr, ev_t2 = nullptr, ev_t3 = nullptr, ev_t4 = nullptr;
    if (g_ws.profile) {
        cudaEventCreate(&ev_t0);
        cudaEventCreate(&ev_t1);
        cudaEventCreate(&ev_t2);
        cudaEventCreate(&ev_t3);
        cudaEventCreate(&ev_t4);
        cudaEventRecord(ev_t0, g_ws.stream_attn);
    }

    const size_t p_elems = static_cast<size_t>(N) * D;
    const size_t m_elems = static_cast<size_t>(D) * D;
    const size_t c_elems = static_cast<size_t>(N) * 2;
    const size_t g_elems = static_cast<size_t>(H) * W;

    if (ensure_dev(g_ws.d_P, g_ws.d_P_cap, p_elems) != 0) return -1;
    if (ensure_dev(g_ws.d_M, g_ws.d_M_cap, m_elems) != 0) return -1;
    if (ensure_dev(g_ws.d_Q, g_ws.d_Q_cap, p_elems) != 0) return -1;
    if (ensure_dev(g_ws.d_coords, g_ws.d_coords_cap, c_elems) != 0) return -1;
    if (ensure_dev(g_ws.d_energy, g_ws.d_energy_cap, static_cast<size_t>(N)) != 0) return -1;

    const size_t p_bytes = p_elems * sizeof(double);
    const size_t m_bytes = m_elems * sizeof(double);
    const size_t c_bytes = c_elems * sizeof(int64_t);

    if (ensure_pinned(g_ws.h_pmc_stage, g_ws.h_pmc_cap, p_bytes + m_bytes + c_bytes) != 0) return -1;
    if (ensure_pinned(g_ws.h_energy_stage, g_ws.h_energy_cap, static_cast<size_t>(N)) != 0) return -1;

    // 1. Copy M, coords H2D; compress P with per-row int32 (2^30) when large enough
    bool used_pi32 = false;
    if (!g_ws.no_pi32 && p_elems >= MIN_PI32_ELEMS) {
        if (ensure_dev(g_ws.d_P_i32, g_ws.d_P_i32_cap, p_elems) != 0) return -1;
        if (ensure_dev(g_ws.d_P_scale, g_ws.d_P_scale_cap, static_cast<size_t>(N)) != 0) return -1;
        const size_t chunk_q = static_cast<size_t>(P_CHUNK_ROWS) * D;
        if (chunk_q > g_ws.h_p_stage_q_cap) {
            if (g_ws.h_p_stage_q[0]) CUDA_CHECK(cudaFreeHost(g_ws.h_p_stage_q[0]));
            if (g_ws.h_p_stage_q[1]) CUDA_CHECK(cudaFreeHost(g_ws.h_p_stage_q[1]));
            CUDA_CHECK(cudaHostAlloc(&g_ws.h_p_stage_q[0], chunk_q * sizeof(int32_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&g_ws.h_p_stage_q[1], chunk_q * sizeof(int32_t), cudaHostAllocDefault));
            g_ws.h_p_stage_q_cap = chunk_q;
        }
        if (g_ws.h_p_stage_s_cap < P_CHUNK_ROWS) {
            if (g_ws.h_p_stage_s[0]) CUDA_CHECK(cudaFreeHost(g_ws.h_p_stage_s[0]));
            if (g_ws.h_p_stage_s[1]) CUDA_CHECK(cudaFreeHost(g_ws.h_p_stage_s[1]));
            CUDA_CHECK(cudaHostAlloc(&g_ws.h_p_stage_s[0], P_CHUNK_ROWS * sizeof(double), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&g_ws.h_p_stage_s[1], P_CHUNK_ROWS * sizeof(double), cudaHostAllocDefault));
            g_ws.h_p_stage_s_cap = P_CHUNK_ROWS;
        }

        // Send M and coords first
        std::memcpy(g_ws.h_pmc_stage, M, m_bytes);
        std::memcpy(g_ws.h_pmc_stage + m_bytes, coords, c_bytes);
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_M, g_ws.h_pmc_stage, m_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_coords, g_ws.h_pmc_stage + m_bytes, c_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));

        used_pi32 = true;
        int n_pchunks = (N + P_CHUNK_ROWS - 1) / P_CHUNK_ROWS;
        for (int pc = 0; pc < n_pchunks; ++pc) {
            int r0 = pc * P_CHUNK_ROWS;
            int rlen = std::min(P_CHUNK_ROWS, N - r0);
            int slot = pc & 1;
            if (pc >= 2) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_p_h2d[slot]));
            double pmax = 0.0;
            int pfin = 1;
            host_pack_p_i32_scan(
                P + static_cast<size_t>(r0) * D,
                g_ws.h_p_stage_q[slot],
                g_ws.h_p_stage_s[slot],
                rlen, D, &pmax, &pfin);
            if (!pfin || pmax > 16.0) {
                used_pi32 = false;
                break;
            }
            size_t off_q = static_cast<size_t>(r0) * D;
            CUDA_CHECK(cudaMemcpyAsync(
                g_ws.d_P_i32 + off_q, g_ws.h_p_stage_q[slot],
                static_cast<size_t>(rlen) * D * sizeof(int32_t),
                cudaMemcpyHostToDevice, g_ws.stream_attn));
            CUDA_CHECK(cudaMemcpyAsync(
                g_ws.d_P_scale + r0, g_ws.h_p_stage_s[slot],
                static_cast<size_t>(rlen) * sizeof(double),
                cudaMemcpyHostToDevice, g_ws.stream_attn));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_p_h2d[slot], g_ws.stream_attn));
        }
        if (used_pi32) {
            int ublks = std::min(512, std::max(1, static_cast<int>((p_elems + 255) / 256)));
            unpack_p_i32_to_f64_kernel<<<ublks, 256, 0, g_ws.stream_attn>>>(
                g_ws.d_P_i32, g_ws.d_P_scale, g_ws.d_P, N, D);
        }
    }

    if (!used_pi32) {
        char* pmc_h = g_ws.h_pmc_stage;
        host_memcpy_omp(pmc_h, P, p_bytes);
        std::memcpy(pmc_h + p_bytes, M, m_bytes);
        std::memcpy(pmc_h + p_bytes + m_bytes, coords, c_bytes);
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, pmc_h, p_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_M, pmc_h + p_bytes, m_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_coords, pmc_h + p_bytes + m_bytes, c_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
    }

    if (g_ws.profile) cudaEventRecord(ev_t1, g_ws.stream_attn);

    const double alpha_q = 1.0 / std::sqrt(static_cast<double>(D));
    const double zero = 0.0;
    CUBLAS_CHECK(cublasDgemm(
        g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        D, N, D,
        &alpha_q,
        g_ws.d_M, D,
        g_ws.d_P, D,
        &zero,
        g_ws.d_Q, D));

    const bool try_engine1 =
        (D <= 256) &&
        (g_ws.force_engine != 2) &&
        ((g_ws.force_engine == 1) || (static_cast<int64_t>(N) * N * D > 150000000LL));

    int used_engine = 2;
    bool used_split_u = false;
    double oz_exact_margin = 0.0;
    double err_S_bound = 0.0;
    double oz_max_p = 0.0;

    if (steps == 0) {
        if (try_engine1) {
            if (launch_engine1_prep(N, D) != 0) return -1;
            if (finish_engine1_after_prep(N, D, &used_engine, &used_split_u, &oz_exact_margin, &err_S_bound, &oz_max_p) != 0) return -1;
        } else {
            if (run_engine2_fp64_after_q(N, D) != 0) return -1;
        }
        if (enqueue_attn_tail(N, p_elems, 0) != 0) return -1;
        if (g_ws.profile) cudaEventRecord(ev_t2, g_ws.stream_attn);
        host_memcpy_omp(out_grid, grid, g_elems * sizeof(double));
        if (used_split_u) {
            CUDA_CHECK(cudaEventSynchronize(g_ws.ev_top_ovf));
            if (*g_ws.h_top_ovf != 0) {
                used_split_u = false;
                if (run_engine1_dense_u_all(N, D, oz_exact_margin, true) != 0) return -1;
                if (enqueue_attn_tail(N, p_elems, 0) != 0) return -1;
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
        std::memcpy(out_energy, g_ws.h_energy_stage, static_cast<size_t>(N) * sizeof(double));
        host_scatter_add_cpu(out_grid, out_energy, coords, N, W);
        if (g_ws.profile) {
            cudaEventDestroy(ev_t0); cudaEventDestroy(ev_t1); cudaEventDestroy(ev_t2);
            cudaEventDestroy(ev_t3); cudaEventDestroy(ev_t4);
        }
        return 0;
    }

    const size_t needed_ht = next_pow2(std::max<size_t>(1024, static_cast<size_t>(N) * 2));
    if (needed_ht > g_ws.d_ht_cap) {
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_grid));
        if (g_ws.d_ht_keys) CUDA_CHECK(cudaFree(g_ws.d_ht_keys));
        if (g_ws.d_ht_vals) CUDA_CHECK(cudaFree(g_ws.d_ht_vals));
        CUDA_CHECK(cudaMalloc(&g_ws.d_ht_keys, needed_ht * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&g_ws.d_ht_vals, needed_ht * sizeof(double)));
        g_ws.d_ht_cap = needed_ht;
        int iblocks = std::min(1024, static_cast<int>((needed_ht + 255) / 256));
        init_ht_kernel<<<iblocks, 256, 0, g_ws.stream_grid>>>(g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap);
    }

    bool try_fp32 = (!g_ws.force_fp64_grid) && (steps <= 4000) && (dt >= 0.0) && (dt <= 0.25) && std::isfinite(dt);
    size_t min_grid_bytes = g_elems * (try_fp32 ? sizeof(float) : sizeof(double));
    if (min_grid_bytes > g_ws.d_grid_bytes_cap) {
        size_t new_cap = std::max(min_grid_bytes, g_ws.d_grid_bytes_cap * 2);
        if (g_ws.d_grid0) CUDA_CHECK(cudaFree(g_ws.d_grid0));
        if (g_ws.d_grid1) CUDA_CHECK(cudaFree(g_ws.d_grid1));
        CUDA_CHECK(cudaMalloc(&g_ws.d_grid0, new_cap));
        CUDA_CHECK(cudaMalloc(&g_ws.d_grid1, new_cap));
        g_ws.d_grid_bytes_cap = new_cap;
    }

    bool use_int24_h2d = try_fp32 && (!g_ws.no_int24) && (g_elems >= MIN_INT24_GRID_ELEMS);
    if (use_int24_h2d) {
        size_t i24_bytes = g_elems * 3 + 16;
        if (ensure_dev(g_ws.d_grid_i24, g_ws.d_grid_i24_bytes_cap, i24_bytes) != 0) return -1;
        if (ensure_ovf(std::max<size_t>(4096, g_elems / 64)) != 0) return -1;
    }

    const size_t nchunks = (g_elems + CHUNK_ELEMS - 1) / CHUNK_ELEMS;
    bool h2d_done = false;
    bool use_fp64_grid = !try_fp32;
    bool i24_ok = true;
    size_t i24_started = 0;

    if (try_engine1) {
        if (launch_engine1_prep(N, D) != 0) return -1;
        // Overlap first 2 grid H2D chunks with Q=P@M and prepare_ozaki_stacked_kernel!
        if (use_int24_h2d) {
            size_t pre = std::min<size_t>(nchunks, 2);
            for (size_t c = 0; c < pre; ++c) {
                size_t off = c * CHUNK_ELEMS;
                size_t len = std::min(CHUNK_ELEMS, g_elems - off);
                int slot = static_cast<int>(c & 1);
                double cmax = 0.0;
                int cfin = 1;
                host_f64_to_int24_scan(grid + off, static_cast<uint8_t*>(g_ws.h_grid_stage[slot]), len, &cmax, &cfin);
                if (!cfin) {
                    use_fp64_grid = true;
                    i24_ok = false;
                    break;
                }
                if (cmax > 2.0) {
                    i24_ok = false;
                    if (cmax > 4.0) use_fp64_grid = true;
                    break;
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    g_ws.d_grid_i24 + off * 3,
                    g_ws.h_grid_stage[slot],
                    len * 3,
                    cudaMemcpyHostToDevice,
                    g_ws.stream_grid));
                int ublks = std::min(1024, std::max(1, static_cast<int>(((len >> 2) + 256) / 256)));
                unpack_int24_to_f32_kernel<<<ublks, 256, 0, g_ws.stream_grid>>>(
                    g_ws.d_grid_i24 + off * 3,
                    static_cast<float*>(g_ws.d_grid0) + off,
                    len);
                CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.stream_grid));
                i24_started = c + 1;
            }
        }
        if (finish_engine1_after_prep(N, D, &used_engine, &used_split_u, &oz_exact_margin, &err_S_bound, &oz_max_p) != 0) return -1;
    } else {
        if (run_engine2_fp64_after_q(N, D) != 0) return -1;
    }

    if (enqueue_attn_tail(N, p_elems, steps) != 0) return -1;
    if (g_ws.profile) cudaEventRecord(ev_t2, g_ws.stream_attn);

    // 2a. Finish remaining optimistic int24 H2D chunks (3 bytes/elem = 2.67x compression!)
    if (use_int24_h2d && i24_ok) {
        for (size_t c = i24_started; c < nchunks; ++c) {
            size_t off = c * CHUNK_ELEMS;
            size_t len = std::min(CHUNK_ELEMS, g_elems - off);
            int slot = static_cast<int>(c & 1);
            if (c >= 2) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_h2d[slot]));
            double cmax = 0.0;
            int cfin = 1;
            host_f64_to_int24_scan(grid + off, static_cast<uint8_t*>(g_ws.h_grid_stage[slot]), len, &cmax, &cfin);
            if (!cfin) {
                use_fp64_grid = true;
                i24_ok = false;
                break;
            }
            if (cmax > 2.0) {
                i24_ok = false;
                if (cmax > 4.0) use_fp64_grid = true;
                break;
            }
            CUDA_CHECK(cudaMemcpyAsync(
                g_ws.d_grid_i24 + off * 3,
                g_ws.h_grid_stage[slot],
                len * 3,
                cudaMemcpyHostToDevice,
                g_ws.stream_grid));
            int ublks = std::min(1024, std::max(1, static_cast<int>(((len >> 2) + 256) / 256)));
            unpack_int24_to_f32_kernel<<<ublks, 256, 0, g_ws.stream_grid>>>(
                g_ws.d_grid_i24 + off * 3,
                static_cast<float*>(g_ws.d_grid0) + off,
                len);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.stream_grid));
        }
        if (i24_ok) h2d_done = true;
    }

    // 2b. FP32 H2D fallback (if grid values in (2.0, 4.0] or int24 disabled/small grid)
    if (!h2d_done && !use_fp64_grid) {
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_grid));
        bool f32_ok = true;
        for (size_t c = 0; c < nchunks; ++c) {
            size_t off = c * CHUNK_ELEMS;
            size_t len = std::min(CHUNK_ELEMS, g_elems - off);
            int slot = static_cast<int>(c & 1);
            if (c >= 2) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_h2d[slot]));
            double cmax = 0.0;
            int cfin = 1;
            host_f64_to_f32_scan(grid + off, static_cast<float*>(g_ws.h_grid_stage[slot]), len, &cmax, &cfin);
            if (!cfin || cmax > 4.0) {
                f32_ok = false;
                use_fp64_grid = true;
                break;
            }
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<float*>(g_ws.d_grid0) + off,
                g_ws.h_grid_stage[slot],
                len * sizeof(float),
                cudaMemcpyHostToDevice,
                g_ws.stream_grid));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.stream_grid));
        }
        if (f32_ok) h2d_done = true;
    }

    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stats_done));
    if (used_split_u && *g_ws.h_top_ovf != 0) {
        used_split_u = false;
        if (run_engine1_dense_u_all(N, D, oz_exact_margin, true) != 0) return -1;
        if (enqueue_attn_tail(N, p_elems, steps) != 0) return -1;
        CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stats_done));
    }
    if (!g_ws.h_stats->all_finite || g_ws.h_stats->max_abs_p > 16.0 || g_ws.h_stats->max_energy > 1e5) {
        use_fp64_grid = true;
    }

    if (use_fp64_grid) {
        size_t need64 = g_elems * sizeof(double);
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_grid));
        if (need64 > g_ws.d_grid_bytes_cap) {
            size_t new_cap = std::max(need64, g_ws.d_grid_bytes_cap * 2);
            if (g_ws.d_grid0) CUDA_CHECK(cudaFree(g_ws.d_grid0));
            if (g_ws.d_grid1) CUDA_CHECK(cudaFree(g_ws.d_grid1));
            CUDA_CHECK(cudaMalloc(&g_ws.d_grid0, new_cap));
            CUDA_CHECK(cudaMalloc(&g_ws.d_grid1, new_cap));
            g_ws.d_grid_bytes_cap = new_cap;
        }
        for (size_t c = 0; c < nchunks; ++c) {
            size_t off = c * CHUNK_ELEMS;
            size_t len = std::min(CHUNK_ELEMS, g_elems - off);
            int slot = static_cast<int>(c & 1);
            if (c >= 2) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_h2d[slot]));
            host_memcpy_omp(g_ws.h_grid_stage[slot], grid + off, len * sizeof(double));
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<double*>(g_ws.d_grid0) + off,
                g_ws.h_grid_stage[slot],
                len * sizeof(double),
                cudaMemcpyHostToDevice,
                g_ws.stream_grid));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.stream_grid));
        }
    }

    if (g_ws.profile) cudaEventRecord(ev_t3, g_ws.stream_grid);

    // 3. Phase 2 & Phase 3
    CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_grid, g_ws.ev_attn_done, 0));
    int s_blocks = std::min(256, std::max(1, (N + 255) / 256));

    void* d_final = nullptr;
    bool use_int24_d2h = false;
    if (!use_fp64_grid) {
        scatter_add_to_ht_kernel<<<s_blocks, 256, 0, g_ws.stream_grid>>>(
            g_ws.d_energy, g_ws.d_coords, N, W,
            g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap - 1);
        int a_blocks = std::min(1024, static_cast<int>((g_ws.d_ht_cap + 255) / 256));
        apply_ht_to_grid32_kernel<<<a_blocks, 256, 0, g_ws.stream_grid>>>(
            static_cast<float*>(g_ws.d_grid0), g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap);
        float* f_out = nullptr;
        launch_stencil_f32(
            static_cast<float*>(g_ws.d_grid0),
            static_cast<float*>(g_ws.d_grid1),
            H, W, steps, dt, g_ws.stream_grid, f_out);
        d_final = f_out;

        if (!g_ws.no_int24 && g_elems >= MIN_INT24_GRID_ELEMS) {
            size_t i24_bytes = g_elems * 3 + 16;
            if (ensure_dev(g_ws.d_grid_i24, g_ws.d_grid_i24_bytes_cap, i24_bytes) != 0) return -1;
            if (ensure_ovf(std::max<size_t>(4096, g_elems / 64)) != 0) return -1;
            CUDA_CHECK(cudaMemsetAsync(g_ws.d_ovf_count, 0, sizeof(uint32_t), g_ws.stream_grid));
            int pblks = std::min(1024, std::max(1, static_cast<int>(((g_elems >> 2) + 256) / 256)));
            pack_f32_to_int24_ovf_kernel<<<pblks, 256, 0, g_ws.stream_grid>>>(
                f_out, g_ws.d_grid_i24, g_elems,
                g_ws.d_ovf_count, g_ws.d_ovf_idx, g_ws.d_ovf_val, static_cast<uint32_t>(g_ws.ovf_cap));
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_count, g_ws.d_ovf_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, g_ws.stream_grid));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_ovf_cnt, g_ws.stream_grid));
            use_int24_d2h = true;
        }
    } else {
        scatter_add_grid64_kernel<<<s_blocks, 256, 0, g_ws.stream_grid>>>(
            static_cast<double*>(g_ws.d_grid0), g_ws.d_energy, g_ws.d_coords, N, W);
        double* d_out = nullptr;
        launch_stencil_f64(
            static_cast<double*>(g_ws.d_grid0),
            static_cast<double*>(g_ws.d_grid1),
            H, W, steps, dt, g_ws.stream_grid, d_out);
        d_final = d_out;
    }

    if (g_ws.profile) cudaEventRecord(ev_t4, g_ws.stream_grid);

    // 4. Pipelined D2H + AVX2 conversion
    if (use_int24_d2h) {
        CUDA_CHECK(cudaEventSynchronize(g_ws.ev_ovf_cnt));
        uint32_t ovf_n = *g_ws.h_ovf_count;
        const size_t max_ovf_ok = std::min(g_ws.ovf_cap, std::max<size_t>(4096, g_elems / 32));
        if (ovf_n <= static_cast<uint32_t>(max_ovf_ok)) {
            if (ovf_n > 0) {
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_idx, g_ws.d_ovf_idx, ovf_n * sizeof(uint32_t), cudaMemcpyDeviceToHost, g_ws.stream_grid));
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_val, g_ws.d_ovf_val, ovf_n * sizeof(float), cudaMemcpyDeviceToHost, g_ws.stream_grid));
            }
            for (size_t c = 0; c < nchunks; ++c) {
                size_t off = c * CHUNK_ELEMS;
                size_t len = std::min(CHUNK_ELEMS, g_elems - off);
                int slot = static_cast<int>(c & 1);
                CUDA_CHECK(cudaMemcpyAsync(
                    g_ws.h_grid_stage[slot],
                    g_ws.d_grid_i24 + off * 3,
                    len * 3,
                    cudaMemcpyDeviceToHost,
                    g_ws.stream_grid));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_d2h[slot], g_ws.stream_grid));

                if (c >= 1) {
                    size_t poff = (c - 1) * CHUNK_ELEMS;
                    size_t plen = std::min(CHUNK_ELEMS, g_elems - poff);
                    int pslot = static_cast<int>((c - 1) & 1);
                    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
                    host_int24_to_f64(static_cast<const uint8_t*>(g_ws.h_grid_stage[pslot]), out_grid + poff, plen);
                }
            }
            if (nchunks >= 1) {
                size_t poff = (nchunks - 1) * CHUNK_ELEMS;
                size_t plen = std::min(CHUNK_ELEMS, g_elems - poff);
                int pslot = static_cast<int>((nchunks - 1) & 1);
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
                host_int24_to_f64(static_cast<const uint8_t*>(g_ws.h_grid_stage[pslot]), out_grid + poff, plen);
            }
            if (ovf_n > 0) {
                // Overflow memcpy was enqueued before chunks so it's guaranteed finished
                for (uint32_t k = 0; k < ovf_n; ++k) {
                    out_grid[g_ws.h_ovf_idx[k]] = static_cast<double>(g_ws.h_ovf_val[k]);
                }
            }
        } else {
            use_int24_d2h = false;
        }
    }

    if (!use_int24_d2h) {
        const size_t elem_sz = use_fp64_grid ? sizeof(double) : sizeof(float);
        for (size_t c = 0; c < nchunks; ++c) {
            size_t off = c * CHUNK_ELEMS;
            size_t len = std::min(CHUNK_ELEMS, g_elems - off);
            int slot = static_cast<int>(c & 1);
            CUDA_CHECK(cudaMemcpyAsync(
                g_ws.h_grid_stage[slot],
                static_cast<const char*>(d_final) + off * elem_sz,
                len * elem_sz,
                cudaMemcpyDeviceToHost,
                g_ws.stream_grid));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_d2h[slot], g_ws.stream_grid));

            if (c >= 1) {
                size_t poff = (c - 1) * CHUNK_ELEMS;
                size_t plen = std::min(CHUNK_ELEMS, g_elems - poff);
                int pslot = static_cast<int>((c - 1) & 1);
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
                if (!use_fp64_grid) {
                    host_f32_to_f64(static_cast<const float*>(g_ws.h_grid_stage[pslot]), out_grid + poff, plen);
                } else {
                    host_memcpy_omp(out_grid + poff, g_ws.h_grid_stage[pslot], plen * sizeof(double));
                }
            }
        }
        if (nchunks >= 1) {
            size_t poff = (nchunks - 1) * CHUNK_ELEMS;
            size_t plen = std::min(CHUNK_ELEMS, g_elems - poff);
            int pslot = static_cast<int>((nchunks - 1) & 1);
            CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
            if (!use_fp64_grid) {
                host_f32_to_f64(static_cast<const float*>(g_ws.h_grid_stage[pslot]), out_grid + poff, plen);
            } else {
                host_memcpy_omp(out_grid + poff, g_ws.h_grid_stage[pslot], plen * sizeof(double));
            }
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
    std::memcpy(out_energy, g_ws.h_energy_stage, static_cast<size_t>(N) * sizeof(double));

    if (g_ws.profile) {
        float ms_h2d_pmc = 0, ms_attn = 0, ms_grid_s23 = 0;
        cudaEventElapsedTime(&ms_h2d_pmc, ev_t0, ev_t1);
        cudaEventElapsedTime(&ms_attn, ev_t1, ev_t2);
        cudaEventElapsedTime(&ms_grid_s23, ev_t3, ev_t4);
        std::fprintf(stderr,
            "[PROF] eng=%d spl=%d pi32=%d i24d=%d ovf=%u N=%d D=%d %dx%d T=%d fp64g=%d | pmc=%.2fms attn=%.2fms s23=%.2fms\n",
            used_engine, used_split_u ? 1 : 0, used_pi32 ? 1 : 0, use_int24_d2h ? 1 : 0,
            use_int24_d2h ? *g_ws.h_ovf_count : 0u,
            N, D, H, W, steps, use_fp64_grid ? 1 : 0,
            ms_h2d_pmc, ms_attn, ms_grid_s23);
        cudaEventDestroy(ev_t0);
        cudaEventDestroy(ev_t1);
        cudaEventDestroy(ev_t2);
        cudaEventDestroy(ev_t3);
        cudaEventDestroy(ev_t4);
    }

    return 0;
}
