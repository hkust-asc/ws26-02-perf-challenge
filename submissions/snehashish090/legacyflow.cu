#include "legacyflow.h"
#include "codec20.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <thread>
#include <utility>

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

static constexpr size_t CHUNK_ELEMS = 262144;        // 640 KB c20 / 1 MB FP32 / 2 MB FP64 per stage
static constexpr size_t SMALL_CHUNK_ELEMS = 131072;  // 320 KB c20 / 512 KB FP32 / 1 MB FP64 per stage
static constexpr int STAGE_SLOTS = 4;
static constexpr int D2H_RING_SLOTS = 8;
static constexpr int MAX_SKEW_PANELS = 16;
static constexpr size_t NT_STORE_MIN_OUTPUT_ELEMS = 2000000;
static constexpr size_t MIN_INT24_GRID_ELEMS = 524288;
static constexpr int SH_HT_CAP = 512;
static constexpr int MAX_TOP_PER_ROW = 4096;
static constexpr float SPLIT_U_THR = 7.0f;
static constexpr uint64_t EMPTY_KEY = ~0ULL;
static constexpr int MAX_P_CHUNKS = 8;
static constexpr size_t MIN_STREAM_P_ELEMS = 512 * 1024;
static constexpr int MIN_STREAM_P_CHUNK_ROWS = 256;
static constexpr int P_CHUNK_SLOTS = 2;

static constexpr float INT24_DEQ_SCALE_F = 2.0f / 8388607.0f;

struct AttnStats {
    double max_abs_p;
    double max_energy;
    int all_finite;
    int pad;
};

struct D2HRingJob {
    size_t out_off;
    size_t n_elems;
    int slot;
    cudaEvent_t ev_ready;
};

struct FlashPrep {
    double gmax;  // max_j ||P_j||_2
    int flag;     // bit0: gap too large for the SHIFT variant; bit1: non-finite input
};

struct K3Stats {
    double max_q_norm;
    double max_p_norm;
    double max_q_rem;
    double max_p_rem;
    double max_q1_norm;
    double max_p1_norm;
    double max_q0s_err;
    double max_p0s_err;
    double max_abs_p;
    double max_abs_q;
    int all_finite;
    int pad;
};

struct AttnFlagsOut {
    double max_energy;
    int flag_cnt;
    int top_ovf;
    int energy_nonfinite;
    int pad;
};

struct Workspace {
    bool initialized = false;
    int profile = 0;
    int profile_attn = 0;
    cudaEvent_t prof_ev[128] = {};
    const char* prof_lbl[128] = {};
    int prof_n = 0;
    int force_engine = 0;  // 0=auto, 1=FP16-K3 cuBLAS, 2=FP64
    int flash_max_d = 32;  // D<=32 direct FlashAttention; D<=64 Flash fallback on overflow
    int use_p_f32 = 1;     // 1=FP32 streamed P H2D on Engine 1 (N>=2048), 0=FP64
    int score_algo_override = -999;
    int utail_algo_override = -999;
    int ops_occ2 = 0;

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream_attn = nullptr;
    cudaStream_t stream_aux = nullptr;
    cudaStream_t stream_grid = nullptr;
    cudaStream_t stream_d2h = nullptr;   // final pack + device->host transport
    cudaEvent_t ev_attn_done = nullptr;
    cudaEvent_t ev_stats_done = nullptr;
    cudaEvent_t ev_oz_stats_done = nullptr;
    cudaEvent_t ev_stage_h2d[STAGE_SLOTS] = {};
    cudaEvent_t ev_stage_d2h[STAGE_SLOTS] = {};
    cudaEvent_t ev_ovf_cnt = nullptr;

    // Streamed-P overlap: dedicated non-blocking H2D stream + per-chunk done events
    cudaStream_t stream_h2d = nullptr;
    cudaEvent_t ev_pchunk[MAX_P_CHUNKS] = {};
    void* h_pchunk[P_CHUNK_SLOTS] = {nullptr, nullptr};
    size_t h_pchunk_cap_bytes = 0;

    // Pinned host staging
    void* h_grid_stage[STAGE_SLOTS] = {};
    size_t h_grid_stage_bytes = 0;
    // D2H-exclusive staging chain.  The skewed schedule overlaps the H2D
    // encode of a later panel with the D2H decode of an earlier one, so the two
    // directions must not share staging slots or the packed int24 device buffer.
    void* h_grid_stage_out[D2H_RING_SLOTS] = {};
    cudaEvent_t ev_d2h_ring[D2H_RING_SLOTS] = {};
    cudaEvent_t ev_panel_done[MAX_SKEW_PANELS] = {};
    // Persistent D2H decode worker for full-duplex B-panel skew (LF_SKEW_MT=1)
    D2HRingJob d2h_jobs[D2H_RING_SLOTS] = {};
    std::thread d2h_worker;
    std::mutex d2h_mtx;
    std::condition_variable d2h_cv_work;
    std::condition_variable d2h_cv_done;
    std::atomic<uint64_t> d2h_head{0};
    std::atomic<uint64_t> d2h_tail{0};
    std::atomic<bool> d2h_stop{false};
    std::atomic<bool> d2h_abort{false};
    std::atomic<bool> d2h_err{false};
    bool d2h_worker_started = false;
    double* d2h_out_grid = nullptr;
    bool d2h_nt_store = false;

    double* h_energy_stage = nullptr;
    size_t h_energy_cap = 0;
    char* h_pmc_stage = nullptr;
    size_t h_pmc_cap = 0;
    AttnStats* h_stats = nullptr;
    K3Stats* h_oz_stats = nullptr;
    AttnFlagsOut* h_attn_flags = nullptr;
    uint32_t* h_ovf_count = nullptr;
    uint32_t* h_ovf_idx = nullptr;
    float* h_ovf_val = nullptr;
    size_t ovf_cap = 0;

    // Device buffers (grow-only)
    double* d_P = nullptr;
    size_t d_P_cap = 0;
    double* d_M = nullptr;
    size_t d_M_cap = 0;
    double* d_Q = nullptr;
    size_t d_Q_cap = 0;
    int64_t* d_coords = nullptr;
    size_t d_coords_cap = 0;
    double* d_energy = nullptr;
    size_t d_energy_cap = 0;
    AttnStats* d_stats = nullptr;
    K3Stats* d_oz_stats = nullptr;

    // Engine 1: Unnormalized floating-point 2-slice FP16-K3 (K=3*D_pad) score GEMM
    // + pure-FP32 one-pass softmax + 1-GEMM FP16-TC U_tail + FP64-accum sparse_top.
    half* d_Q3 = nullptr;
    size_t d_Q3_cap = 0;
    half* d_P3 = nullptr;
    size_t d_P3_cap = 0;
    half* d_Ph_raw = nullptr;
    size_t d_Ph_raw_cap = 0;
    float* d_P_f32 = nullptr;
    size_t d_P_f32_cap = 0;
    float* d_P_raw_f32 = nullptr;
    size_t d_P_raw_f32_cap = 0;

<<<<<<< HEAD
    // Single combined score buffer + single FP16 tail buffer + 8B uint2 top list
    // (x = col, y = __float_as_uint(weight)).
=======
    // Single combined score buffer + single FP16 tail buffer + compact 4B top col list.
>>>>>>> 6d8ec9a (v13)
    float* d_S = nullptr;
    size_t d_S_cap = 0;
    half* d_A_tail_h = nullptr;
    size_t d_A_tail_h_cap = 0;
    float* d_U_tail = nullptr;
    size_t d_U_tail_cap = 0;
<<<<<<< HEAD
    double* d_tail_frac = nullptr;
    size_t d_tail_frac_cap = 0;
=======
>>>>>>> 6d8ec9a (v13)
    double* d_drop_bound = nullptr;
    size_t d_drop_bound_cap = 0;
    float* d_row_max = nullptr;
    size_t d_row_max_cap = 0;
<<<<<<< HEAD
    uint2* d_top_entries = nullptr;
    size_t d_top_entries_cap = 0;
=======
    uint32_t* d_top_cols = nullptr;
    size_t d_top_cols_cap = 0;
>>>>>>> 6d8ec9a (v13)
    uint32_t* d_top_cnt = nullptr;
    size_t d_top_cnt_cap = 0;
    AttnFlagsOut* d_attn_flags = nullptr;
    int* d_flag_idx = nullptr;
    size_t d_flag_idx_cap = 0;
    double* d_flag_S = nullptr;
    size_t d_flag_S_cap = 0;
    double* d_flag_Q = nullptr;
    size_t d_flag_Q_cap = 0;
    double* d_flag_U = nullptr;
    size_t d_flag_U_cap = 0;
    double* d_flag_lsum = nullptr;
    size_t d_flag_lsum_cap = 0;
    cudaEvent_t ev_flag_cnt = nullptr;
    bool recomp_pending = false;
    double* d_row_sum = nullptr;
    size_t d_row_sum_cap = 0;

    // Fused FP64 FlashAttention (D <= 64) scratch
    double* d_fshift = nullptr;
    size_t d_fshift_cap = 0;
    FlashPrep* d_fprep = nullptr;
    size_t d_fprep_cap = 0;
    FlashPrep* h_fprep = nullptr;
    size_t h_fprep_cap = 0;
    int flash_min_n = 4096;
    int flash_shift_min_n = 1024;

    // Engine 2 FP64 strip buffers
    double* d_S_strip = nullptr;
    size_t d_S_strip_cap = 0;
    double* d_U_strip = nullptr;
    size_t d_U_strip_cap = 0;

    // Grid ping-pong + c20 code + overflow buffers
    void* d_grid0 = nullptr;
    void* d_grid1 = nullptr;
    size_t d_grid_bytes_cap = 0;
    uint8_t* d_grid_i24 = nullptr;
    size_t d_grid_i24_bytes_cap = 0;
    uint8_t* d_grid_i24_out = nullptr;
    size_t d_grid_i24_out_cap = 0;
    uint32_t* d_ovf_count = nullptr;
    uint32_t* d_ovf_idx = nullptr;
    float* d_ovf_val = nullptr;
    // Time-skewed panel sync events
    cudaEvent_t ev_panel_h2d[2] = {};
    cudaEvent_t ev_pm_done = nullptr;
    cudaEvent_t ev_r0_done = nullptr;

    // Global FP64 scatter hash table
    uint64_t* d_ht_keys = nullptr;
    double* d_ht_vals = nullptr;
    size_t d_ht_cap = 0;
};

static Workspace g_ws;

static inline void prof_mark(const char* lbl) {
    if (!g_ws.profile_attn || g_ws.prof_n >= 128) return;
    int i = g_ws.prof_n++;
    g_ws.prof_lbl[i] = lbl;
    cudaEventRecord(g_ws.prof_ev[i], g_ws.stream_attn);
}

static inline double host_now_ms() {
    using clk = std::chrono::steady_clock;
    static const clk::time_point t0 = clk::now();
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

static cublasGemmAlgo_t score_gemm_algo(int N) {
    if (g_ws.score_algo_override != -999) {
        return static_cast<cublasGemmAlgo_t>(g_ws.score_algo_override);
    }
    return static_cast<cublasGemmAlgo_t>((N >= 24576) ? 108 : -1);
}

static cublasGemmAlgo_t utail_gemm_algo() {
    if (g_ws.utail_algo_override != -999) {
        return static_cast<cublasGemmAlgo_t>(g_ws.utail_algo_override);
    }
    return CUBLAS_GEMM_DEFAULT_TENSOR_OP;
}

static int compute_bstrip(int N, int D) {
    (void)D;
    const int N_pad = ((N + 7) / 8) * 8;
    const size_t budget_bytes = static_cast<size_t>(8) * 1024 * 1024 * 1024;
<<<<<<< HEAD
    // Per strip row: d_S (4B) + d_A_tail_h (2B) + d_top_entries (MAX_TOP_PER_ROW * 8B).
    const size_t per_row = static_cast<size_t>(N_pad) * 6 +
                           static_cast<size_t>(MAX_TOP_PER_ROW) * sizeof(uint2);
=======
    // Per strip row: d_S (4B) + d_A_tail_h (2B) + d_top_cols (MAX_TOP_PER_ROW * 4B).
    const size_t per_row = static_cast<size_t>(N_pad) * 6 +
                           static_cast<size_t>(MAX_TOP_PER_ROW) * sizeof(uint32_t);
>>>>>>> 6d8ec9a (v13)
    size_t max_rows = budget_bytes / std::max<size_t>(per_row, 1);
    if (max_rows >= static_cast<size_t>(N)) return N;
    if (max_rows < 1024) max_rows = 1024;
    int nstrips = static_cast<int>((static_cast<size_t>(N) + max_rows - 1) / max_rows);
    int b = (N + nstrips - 1) / nstrips;
    b = (b + 7) & ~7;
    return std::min(N, std::max(1024, b));
}

static inline size_t choose_chunk_elems(size_t g_elems) {
    if (g_elems < static_cast<size_t>(4) * SMALL_CHUNK_ELEMS) {
        size_t c = (g_elems + 3) / 4;
        c = (c + 7) & ~static_cast<size_t>(7);
        return std::max<size_t>(8192, std::min<size_t>(CHUNK_ELEMS, c));
    }
    return (g_elems >= 3000000) ? CHUNK_ELEMS : SMALL_CHUNK_ELEMS;
}

// D2H + host decode pipelines best with smaller chunks (less CPU/DMA
// contention per stage): cap the D2H ring chunk at 128K elements.
static inline size_t choose_d2h_chunk_elems(size_t g_elems) {
    size_t c = choose_chunk_elems(g_elems);
    return std::min<size_t>(c, SMALL_CHUNK_ELEMS);
}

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

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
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
__device__ __forceinline__ int32_t load_i24_dev(const uint8_t* p) {
    uint32_t u = static_cast<uint32_t>(p[0]) |
                 (static_cast<uint32_t>(p[1]) << 8) |
                 (static_cast<uint32_t>(p[2]) << 16);
    return static_cast<int32_t>(u << 8) >> 8;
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
        uint32_t w0 = __ldg(src_w + g * 3 + 0);
        uint32_t w1 = __ldg(src_w + g * 3 + 1);
        uint32_t w2 = __ldg(src_w + g * 3 + 2);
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

// Byte-safe int24 unpack for arbitrary (possibly unaligned) band offsets.
__global__ void unpack_int24_to_f32_band_kernel(
    const uint8_t* __restrict__ src3,
    float* __restrict__ dst,
    size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t u = static_cast<uint32_t>(__ldg(src3 + i * 3)) |
                     (static_cast<uint32_t>(__ldg(src3 + i * 3 + 1)) << 8) |
                     (static_cast<uint32_t>(__ldg(src3 + i * 3 + 2)) << 16);
        int32_t q = static_cast<int32_t>(u << 8) >> 8;
        dst[i] = static_cast<float>(q) * INT24_DEQ_SCALE_F;
    }
}

static inline void launch_unpack_int24_to_f32(
    const uint8_t* src3, float* dst, size_t len, cudaStream_t stream) {
    if (len == 0) return;
    if (((reinterpret_cast<uintptr_t>(src3) & 3u) == 0) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0)) {
        const size_t n4 = len >> 2;
        const int ublks = std::min(1024, std::max(1, static_cast<int>((n4 + 255) / 256)));
        unpack_int24_to_f32_kernel<<<ublks, 256, 0, stream>>>(src3, dst, len);
    } else {
        const int ublks = std::min(1024, std::max(1, static_cast<int>((len + 255) / 256)));
        unpack_int24_to_f32_band_kernel<<<ublks, 256, 0, stream>>>(src3, dst, len);
    }
}

__global__ void pack_f32_to_c20_ovf_kernel(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_buf,
    size_t n,
    uint32_t* __restrict__ ovf_count,
    uint32_t* __restrict__ ovf_idx,
    float* __restrict__ ovf_val,
    uint32_t ovf_cap,
    uint32_t base_elem_idx = 0) {
    const size_t ngroups = (n + lf20::GROUP - 1) / lf20::GROUP;
    const bool src_aligned = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0);
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(dst_buf);
    for (size_t g = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         g < ngroups;
         g += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t base = g * lf20::GROUP;
        uint32_t hi = 0;
        uint32_t lo[4] = {0u, 0u, 0u, 0u};
        if (src_aligned && (base + lf20::GROUP <= n)) {
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(src + base));
            const float4 v1 = __ldg(reinterpret_cast<const float4*>(src + base + 4));
            const float xs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            #pragma unroll
            for (int k = 0; k < lf20::GROUP; ++k) {
                const float x = xs[k];
                if (!isfinite(x) || fabsf(x) > static_cast<float>(lf20::RANGE)) {
                    const uint32_t pos = atomicAdd(ovf_count, 1u);
                    if (pos < ovf_cap) {
                        ovf_idx[pos] = base_elem_idx + static_cast<uint32_t>(base + static_cast<size_t>(k));
                        ovf_val[pos] = x;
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
                hi |= h << (4 * k);
                lo[k >> 1] |= (static_cast<uint32_t>(code) & 0xFFFFu) << ((k & 1) * 16);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < lf20::GROUP; ++k) {
                const size_t i = base + static_cast<size_t>(k);
                if (i >= n) continue;
                const float x = __ldg(src + i);
                if (!isfinite(x) || fabsf(x) > static_cast<float>(lf20::RANGE)) {
                    const uint32_t pos = atomicAdd(ovf_count, 1u);
                    if (pos < ovf_cap) {
                        ovf_idx[pos] = base_elem_idx + static_cast<uint32_t>(i);
                        ovf_val[pos] = x;
                    }
                    continue;
                }
                const float ax = fabsf(x);
                const float zf = 0.1f + ax;
                const uint32_t u = __float_as_uint(zf);
                const uint32_t du = static_cast<uint32_t>(u) - lf20::B0;
                int code = __float2int_rn(static_cast<float>(du) * lf20::SCALE_ENC_F);
                if (code < 0) code = 0;
                if (code > static_cast<int>(lf20::MAG_DEN)) code = static_cast<int>(lf20::MAG_DEN);
                const uint32_t sgn = (__float_as_uint(x) >> 31) & 1u;
                const uint32_t h = ((sgn << 3) | (static_cast<uint32_t>(code) >> 16)) & 0xFu;
                hi |= h << (4 * k);
                lo[k >> 1] |= (static_cast<uint32_t>(code) & 0xFFFFu) << ((k & 1) * 16);
            }
        }
        dst_w[g * lf20::WORDS_PER_GROUP + 0] = hi;
        dst_w[g * lf20::WORDS_PER_GROUP + 1] = lo[0];
        dst_w[g * lf20::WORDS_PER_GROUP + 2] = lo[1];
        dst_w[g * lf20::WORDS_PER_GROUP + 3] = lo[2];
        dst_w[g * lf20::WORDS_PER_GROUP + 4] = lo[3];
    }
}

// -----------------------------------------------------------------------------
// Engine 1: Unnormalized Floating-Point 2-Slice FP16-K3 (K = 3 * D_pad)
// + Pure-FP32 One-Pass Softmax + 1-GEMM U_tail + FP64-Accum Sparse Top
// -----------------------------------------------------------------------------
__global__ void init_k3_stats_kernel(K3Stats* out) {
    out->max_q_norm = 0.0;
    out->max_p_norm = 0.0;
    out->max_q_rem = 0.0;
    out->max_p_rem = 0.0;
    out->max_q1_norm = 0.0;
    out->max_p1_norm = 0.0;
    out->max_q0s_err = 0.0;
    out->max_p0s_err = 0.0;
    out->max_abs_p = 0.0;
    out->max_abs_q = 0.0;
    out->all_finite = 1;
    out->pad = 0;
}

__global__ void unpack_p_f32_to_f64_kernel(
    const float* __restrict__ src_f32,
    double* __restrict__ dst_f64,
    size_t n) {
    const size_t n4 = n >> 2;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src_f32) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(dst_f64) & 15u) == 0);
    if (aligned) {
        const float4* s4 = reinterpret_cast<const float4*>(src_f32);
        double2* d2 = reinterpret_cast<double2*>(dst_f64);
        for (size_t g = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
             g < n4;
             g += static_cast<size_t>(gridDim.x) * blockDim.x) {
            const float4 f = __ldg(s4 + g);
            d2[2 * g + 0] = make_double2(static_cast<double>(f.x), static_cast<double>(f.y));
            d2[2 * g + 1] = make_double2(static_cast<double>(f.z), static_cast<double>(f.w));
        }
        const size_t tail = n4 << 2;
        if (blockIdx.x == 0 && threadIdx.x < (n - tail)) {
            const size_t i = tail + threadIdx.x;
            dst_f64[i] = static_cast<double>(src_f32[i]);
        }
    } else {
        for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
             i < n;
             i += static_cast<size_t>(gridDim.x) * blockDim.x) {
            dst_f64[i] = static_cast<double>(__ldg(src_f32 + i));
        }
    }
}

// Single-pass floating-point 2-slice prep for K = 3 * D_pad:
//   x = h0 + (1/64) * h1s + rem,  h0s = half(h0 * 2^-6),  h1s = half((x - h0) * 64)
//   Q3 slots: [h0s | h1s | h0],   P3 slots: [h1s | h0s | h0]
// Small cross-terms (slots 0, 1) accumulate first in FP32 before slot 2 (h0*h0),
// and d_S emits exact final scores directly without sq/sp rescaling.
__global__ void prepare_fp16_k3_kernel(
    const double* __restrict__ Q,
    const double* __restrict__ P,
    int N,
    int N_pad,
    int D,
    int D_pad,
    half* __restrict__ Q3,
    half* __restrict__ P3,
    half* __restrict__ Ph_raw,
    float* __restrict__ P_f32,
    int write_p_f32,
    K3Stats* __restrict__ stats,
    int q0,
    int qb,
    int p0,
    int pb) {
    (void)N_pad;
    const int wid_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid_global >= qb + pb) return;

    const bool is_p = (wid_global >= qb);
    const int row = is_p ? (p0 + wid_global - qb) : (q0 + wid_global);
    const int stride3 = 3 * D_pad;
    half* dst = (is_p ? P3 : Q3) + static_cast<size_t>(row) * stride3;
    const half z = __float2half(0.0f);

    if (row >= N) {
        for (int d = lane; d < stride3; d += 32) dst[d] = z;
        for (int d = lane; d < D_pad; d += 32) {
            Ph_raw[static_cast<size_t>(row) * D_pad + d] = z;
            P_f32[static_cast<size_t>(row) * D_pad + d] = 0.0f;
        }
        return;
    }

    const double* src = (is_p ? P : Q) + static_cast<size_t>(row) * D;
    double lmax = 0.0;
    double lnorm2 = 0.0;
    double lrem2 = 0.0;
    double lt1_2 = 0.0;
    double lerr0s_2 = 0.0;
    int lfin = 1;

    for (int d = lane; d < D_pad; d += 32) {
        if (d < D) {
            double v = __ldg(src + d);
            if (!isfinite(v)) {
                lfin = 0;
                v = 0.0;
            }
            const float vf = static_cast<float>(v);
            lmax = fmax(lmax, fabs(v));
            lnorm2 = fma(v, v, lnorm2);

            const half h0 = __float2half(vf);
            const double h0d = static_cast<double>(__half2float(h0));
            const half h0s = __float2half(static_cast<float>(h0d * (1.0 / 64.0)));
            const double h0sd = static_cast<double>(__half2float(h0s));
            const half h1s = __float2half(static_cast<float>((v - h0d) * 64.0));
            const double t1 = static_cast<double>(__half2float(h1s)) * (1.0 / 64.0);
            const double rem = (v - h0d) - t1;
            const double err0s = h0d - h0sd * 64.0;

            if (!is_p) {
                dst[0 * D_pad + d] = h0s;
                dst[1 * D_pad + d] = h1s;
                dst[2 * D_pad + d] = h0;
            } else {
                dst[0 * D_pad + d] = h1s;
                dst[1 * D_pad + d] = h0s;
                dst[2 * D_pad + d] = h0;
                Ph_raw[static_cast<size_t>(row) * D_pad + d] = h0;
                if (write_p_f32) P_f32[static_cast<size_t>(row) * D_pad + d] = vf;
            }

            lrem2 = fma(rem, rem, lrem2);
            lt1_2 = fma(t1, t1, lt1_2);
            lerr0s_2 = fma(err0s, err0s, lerr0s_2);
        } else {
            dst[0 * D_pad + d] = z;
            dst[1 * D_pad + d] = z;
            dst[2 * D_pad + d] = z;
            if (is_p) {
                Ph_raw[static_cast<size_t>(row) * D_pad + d] = z;
                if (write_p_f32) P_f32[static_cast<size_t>(row) * D_pad + d] = 0.0f;
            }
        }
    }

    lmax = warp_reduce_max(lmax);
    lnorm2 = warp_reduce_sum(lnorm2);
    lrem2 = warp_reduce_sum(lrem2);
    lt1_2 = warp_reduce_sum(lt1_2);
    lerr0s_2 = warp_reduce_sum(lerr0s_2);
    lfin = __all_sync(0xffffffffu, lfin);

    if (lane == 0) {
        if (!lfin) {
            atomicAnd(&stats->all_finite, 0);
        } else {
            const double rn = sqrt(lnorm2);
            const double rr = sqrt(lrem2);
            const double r1 = sqrt(lt1_2);
            const double r0e = sqrt(lerr0s_2);
            if (is_p) {
                atomicMaxDoublePos(&stats->max_abs_p, lmax);
                atomicMaxDoublePos(&stats->max_p_norm, rn);
                atomicMaxDoublePos(&stats->max_p_rem, rr);
                atomicMaxDoublePos(&stats->max_p1_norm, r1);
                atomicMaxDoublePos(&stats->max_p0s_err, r0e);
            } else {
                atomicMaxDoublePos(&stats->max_abs_q, lmax);
                atomicMaxDoublePos(&stats->max_q_norm, rn);
                atomicMaxDoublePos(&stats->max_q_rem, rr);
                atomicMaxDoublePos(&stats->max_q1_norm, r1);
                atomicMaxDoublePos(&stats->max_q0s_err, r0e);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Pure-FP32 one-pass streaming split softmax over unnormalized FP32 scores d_S:
// zero sq/sp loads, zero FP64 arithmetic on the N^2 tail/drop path, emitting
// ONLY A_tail_h (2 B/elem) and 8-byte uint2 top entries (6 B/elem HBM total).
// -----------------------------------------------------------------------------
#define OPS_SMEM_RESERVE 1024
#define OPS_BIG_THREADS 1024
#define OPS_SMALL_THREADS 512
#define OPS_SMALL_N 8192

template <int THREADS>
__global__ __launch_bounds__(THREADS)
void fp16k3_splitsm_stream_kernel(
    const float* __restrict__ S,
    int bs,
    int N,
    int N_pad,
    float thr_u,
    half* __restrict__ A_tail_h,
<<<<<<< HEAD
    uint2* __restrict__ top_entries,
    uint32_t* __restrict__ top_cnt,
    double* __restrict__ row_sum_out,
    double* __restrict__ tail_frac_out,
=======
    uint32_t* __restrict__ top_cols,
    uint32_t* __restrict__ top_cnt,
    double* __restrict__ tail_sum_out,
>>>>>>> 6d8ec9a (v13)
    double* __restrict__ drop_bound_out,
    float* __restrict__ row_max_out,
    int* __restrict__ ovf_flag,
    int cache_vec) {
    extern __shared__ float ops_cache[];

    const int r = blockIdx.x;
    if (r >= bs) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = THREADS >> 5;
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(N_pad);
    const float* srow = S + row_off;
    const float4* s_v = reinterpret_cast<const float4*>(srow);
    float4* cache_v = reinterpret_cast<float4*>(ops_cache);
    uint2* out_h_v = reinterpret_cast<uint2*>(A_tail_h + row_off);
    const half z = __float2half(0.0f);

<<<<<<< HEAD
    __shared__ double sm_l[nwarps];
=======
>>>>>>> 6d8ec9a (v13)
    __shared__ double sm_t[nwarps];
    __shared__ double sm_d[nwarps];
    __shared__ float sm_mx[nwarps];
    __shared__ float sh_max;
    __shared__ uint32_t sh_cnt;
    __shared__ int sh_ovf;
    if (tid == 0) { sh_cnt = 0; sh_ovf = 0; }

    const int vec_n = N >> 2;
    const int vec_iters = (vec_n + THREADS - 1) / THREADS;
    const int cache_n = (cache_vec < vec_n) ? cache_vec : vec_n;

    // Phase 1: pure-FP32 single HBM read of d_S + row max + dynamic smem cache.
    float lmax0 = -INFINITY, lmax1 = -INFINITY, lmax2 = -INFINITY, lmax3 = -INFINITY;
#pragma unroll 2
    for (int it = 0; it < vec_iters; ++it) {
        const int jv = tid + it * THREADS;
        if (jv < vec_n) {
            const float4 h = __ldg(s_v + jv);
            lmax0 = fmaxf(lmax0, h.x);
            lmax1 = fmaxf(lmax1, h.y);
            lmax2 = fmaxf(lmax2, h.z);
            lmax3 = fmaxf(lmax3, h.w);
            if (jv < cache_n) cache_v[jv] = h;
        }
    }
    for (int j = (vec_n << 2) + tid; j < N; j += THREADS) {
        lmax0 = fmaxf(lmax0, __ldg(srow + j));
    }
    float lmax = warp_reduce_max_f32(fmaxf(fmaxf(lmax0, lmax1), fmaxf(lmax2, lmax3)));
    if (lane == 0) sm_mx[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? sm_mx[lane] : -INFINITY;
        v = warp_reduce_max_f32(v);
        if (lane == 0) sh_max = v;
    }
    __syncthreads();

    const float shift_f = sh_max;
    const float drop_lim = -(thr_u + 16.0f);
<<<<<<< HEAD
    uint2* my_top = top_entries + static_cast<size_t>(r) * MAX_TOP_PER_ROW;
    double lsum_top = 0.0;
    float lsum_tail = 0.0f;
    float lsum_drop = 0.0f;

    // Phase 2: pure-FP32 classify from smem cache -> A_tail_h + uint2 top list.
=======
    uint32_t* my_top = top_cols + static_cast<size_t>(r) * MAX_TOP_PER_ROW;
    float lsum_tail = 0.0f;
    float lsum_drop = 0.0f;

    // Phase 2: pure-FP32 classify from smem cache -> A_tail_h + 4B top col list.
    // Top weights are computed directly in exact FP64 inside sparse_u_top_f4_kernel
    // using P_f32 already in registers (eliminating Volta HMMA truncation error!).
>>>>>>> 6d8ec9a (v13)
#pragma unroll 2
    for (int it = 0; it < vec_iters; ++it) {
        const int jv = tid + it * THREADS;
        int nhit = 0;
<<<<<<< HEAD
        uint2 hits[4];
=======
        uint32_t hits[4];
>>>>>>> 6d8ec9a (v13)
        if (jv < vec_n) {
            const int j = jv << 2;
            const float4 h = (jv < cache_n) ? cache_v[jv] : __ldg(s_v + jv);
            const float hv[4] = {h.x, h.y, h.z, h.w};
            half ah[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float d = hv[k] - shift_f;
                if (!(d <= 30.0f)) {
                    atomicExch(&sh_ovf, 1);
                    ah[k] = z;
                } else if (d >= -thr_u) {
<<<<<<< HEAD
                    const float w = expf(d);
                    lsum_top += static_cast<double>(w);
                    hits[nhit++] = make_uint2(static_cast<uint32_t>(j + k), __float_as_uint(w));
=======
                    hits[nhit++] = static_cast<uint32_t>(j + k);
>>>>>>> 6d8ec9a (v13)
                    ah[k] = z;
                } else if (d < drop_lim) {
                    lsum_drop += __expf(fmaxf(d, -85.0f));
                    ah[k] = z;
                } else {
                    const float a = __expf(d + thr_u);
                    lsum_tail += a;
                    ah[k] = __float2half(a);
                }
            }
            const half2 h01 = __halves2half2(ah[0], ah[1]);
            const half2 h23 = __halves2half2(ah[2], ah[3]);
            uint2 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&h01);
            pk.y = *reinterpret_cast<const uint32_t*>(&h23);
            out_h_v[jv] = pk;
        }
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
            }
        }
    }

    for (int j = (vec_n << 2) + tid; j < N_pad; j += THREADS) {
        half ah = z;
        if (j < N) {
            const float d = __ldg(srow + j) - shift_f;
            if (!(d <= 30.0f)) {
                atomicExch(&sh_ovf, 1);
            } else if (d >= -thr_u) {
<<<<<<< HEAD
                const float w = expf(d);
                lsum_top += static_cast<double>(w);
                uint32_t p = atomicAdd(&sh_cnt, 1u);
                if (p < MAX_TOP_PER_ROW) my_top[p] = make_uint2(static_cast<uint32_t>(j), __float_as_uint(w));
=======
                uint32_t p = atomicAdd(&sh_cnt, 1u);
                if (p < MAX_TOP_PER_ROW) my_top[p] = static_cast<uint32_t>(j);
>>>>>>> 6d8ec9a (v13)
            } else if (d < drop_lim) {
                lsum_drop += __expf(fmaxf(d, -85.0f));
            } else {
                const float a = __expf(d + thr_u);
                lsum_tail += a;
                ah = __float2half(a);
            }
        }
        A_tail_h[row_off + j] = ah;
    }

    const double tail_scale_d = exp(-static_cast<double>(thr_u));
<<<<<<< HEAD
    const double ltail_d = static_cast<double>(lsum_tail) * tail_scale_d;
    double lsum = warp_reduce_sum(lsum_top + ltail_d);
    double tsum = warp_reduce_sum(ltail_d);
    double dsum = warp_reduce_sum(static_cast<double>(lsum_drop));
    if (lane == 0) { sm_l[wid] = lsum; sm_t[wid] = tsum; sm_d[wid] = dsum; }
    __syncthreads();
    if (tid == 0 && sh_ovf) atomicExch(ovf_flag, 1);
    if (wid == 0) {
        double v = (lane < nwarps) ? sm_l[lane] : 0.0;
        double tv = (lane < nwarps) ? sm_t[lane] : 0.0;
        double dv = (lane < nwarps) ? sm_d[lane] : 0.0;
        v = warp_reduce_sum(v);
        tv = warp_reduce_sum(tv);
        dv = warp_reduce_sum(dv);
        if (lane == 0) {
            row_sum_out[r] = v;
            tail_frac_out[r] = (v > 0.0) ? (tv / v) : 0.0;
=======
    double tsum = warp_reduce_sum(static_cast<double>(lsum_tail) * tail_scale_d);
    double dsum = warp_reduce_sum(static_cast<double>(lsum_drop));
    if (lane == 0) { sm_t[wid] = tsum; sm_d[wid] = dsum; }
    __syncthreads();
    if (tid == 0 && sh_ovf) atomicExch(ovf_flag, 1);
    if (wid == 0) {
        double tv = (lane < nwarps) ? sm_t[lane] : 0.0;
        double dv = (lane < nwarps) ? sm_d[lane] : 0.0;
        tv = warp_reduce_sum(tv);
        dv = warp_reduce_sum(dv);
        if (lane == 0) {
            tail_sum_out[r] = tv;
>>>>>>> 6d8ec9a (v13)
            drop_bound_out[r] = dv * 1.02;
            row_max_out[r] = sh_max;
            top_cnt[r] = sh_cnt;  // uncapped for exact per-row top_trunc check
        }
    }
}

static int launch_engine1_onepass_softmax(int bs, int N, int N_pad) {
    static int smem_cap = -1;
    if (smem_cap < 0) {
        cudaDeviceProp prop;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
            return -1;
        }
        const int cap_bytes = static_cast<int>(prop.sharedMemPerBlockOptin) - OPS_SMEM_RESERVE;
        smem_cap = (cap_bytes > 16) ? (cap_bytes / 16) : -1;
        if (smem_cap < 0) {
            smem_cap = 0;
        } else {
            auto cfg_ops = [&](const void* fn) -> bool {
                return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, cap_bytes) == cudaSuccess &&
                       cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared) == cudaSuccess;
            };
            if (!cfg_ops(reinterpret_cast<const void*>(fp16k3_splitsm_stream_kernel<OPS_BIG_THREADS>)) ||
                !cfg_ops(reinterpret_cast<const void*>(fp16k3_splitsm_stream_kernel<OPS_SMALL_THREADS>))) {
                return -1;
            }
        }
    }
    const int vec_n = N >> 2;
    int cache_vec = (smem_cap < vec_n) ? smem_cap : vec_n;
    if (g_ws.ops_occ2 && N > 11520 && N <= 16384) {
        const int occ2_vec = (48 * 1024 - OPS_SMEM_RESERVE) / 16;
        if (cache_vec > occ2_vec) cache_vec = occ2_vec;
    }
    if (cache_vec < 0) cache_vec = 0;
    const int dyn_bytes = cache_vec * 16;
#define LF_OPS_LAUNCH(T)                                                              \
    fp16k3_splitsm_stream_kernel<T><<<bs, T, dyn_bytes, g_ws.stream_attn>>>(          \
        g_ws.d_S, bs, N, N_pad,                                                       \
<<<<<<< HEAD
        SPLIT_U_THR, g_ws.d_A_tail_h, g_ws.d_top_entries, g_ws.d_top_cnt,             \
        g_ws.d_row_sum, g_ws.d_tail_frac, g_ws.d_drop_bound, g_ws.d_row_max,          \
=======
        SPLIT_U_THR, g_ws.d_A_tail_h, g_ws.d_top_cols, g_ws.d_top_cnt,                \
        g_ws.d_row_sum, g_ws.d_drop_bound, g_ws.d_row_max,                            \
>>>>>>> 6d8ec9a (v13)
        &g_ws.d_attn_flags->top_ovf, cache_vec)
    const int use_big = (N > OPS_SMALL_N);
    if (g_ws.profile_attn) {
        std::fprintf(stderr, "[OPS] N=%d bs=%d threads=%d cache_cols=%d dyn=%d B\n",
                     N, bs, use_big ? OPS_BIG_THREADS : OPS_SMALL_THREADS,
                     cache_vec * 4, dyn_bytes);
    }
    (void)cudaGetLastError();
    if (use_big) {
        LF_OPS_LAUNCH(OPS_BIG_THREADS);
    } else {
        LF_OPS_LAUNCH(OPS_SMALL_THREADS);
    }
#undef LF_OPS_LAUNCH
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -1;
}

// 1 warp per row (8 warps/block), 3 compile-time D buckets:
//   D_BUCKET == 0 (D_pad <= 64):  two 16-lane half-warps process 2 top entries concurrently.
//   D_BUCKET == 1 (D_pad <= 128): 32-lane warp with 2-entry software-pipelined __ldg loads.
//   D_BUCKET == 2 (D_pad <= 256): 32-lane warp with dual float4 registers u0/u1.
<<<<<<< HEAD
// Reads compact FP32 P_f32 (float4) + 8-byte uint2 top entries, accumulates in FP64,
// runs per-row runtime guards strictly on lane 0, and fuses block-level max_energy +
// finiteness into AttnFlagsOut so Engine 1 skips compute_attn_stats_kernel completely.
template <int D_BUCKET>
__global__ void sparse_u_top_f4_kernel(
    const float* __restrict__ P_f32,
    const float* __restrict__ U_tail,
    const uint2* __restrict__ top_entries,
    const uint32_t* __restrict__ top_cnt,
    const double* __restrict__ row_sum,
    const double* __restrict__ tail_frac,
=======
// Loads Q[r] once into FP64 registers, reuses P_f32 (float4) already loaded in registers
// to compute exact FP64 dot products & exp(dot - sh_max) for every top entry (zero extra
// P memory traffic, eliminating Volta HMMA truncation error!), accumulates U_top in FP64,
// and fuses block-level max_energy + finiteness into AttnFlagsOut.
template <int D_BUCKET>
__global__ void sparse_u_top_f4_kernel(
    const double* __restrict__ Q,
    const float* __restrict__ P_f32,
    const float* __restrict__ U_tail,
    const uint32_t* __restrict__ top_cols,
    const uint32_t* __restrict__ top_cnt,
    const double* __restrict__ tail_sum,
>>>>>>> 6d8ec9a (v13)
    const double* __restrict__ drop_bound,
    const float* __restrict__ row_max,
    double tail_scale,
    double score_fac,
    double max_p_norm,
    double* __restrict__ energy,
    int* __restrict__ flag_idx,
    AttnFlagsOut* __restrict__ flags,
    int row0,
    int N_total,
    int bs,
    int D,
    int D_pad) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;

    __shared__ double sm_emax[8];
    __shared__ int sm_badf;
    if (threadIdx.x < 8) sm_emax[threadIdx.x] = 0.0;
    if (threadIdx.x == 0) sm_badf = 0;
    __syncthreads();

    if (r < bs) {
    const uint32_t cnt_true = top_cnt[r];
    const uint32_t cnt = min(cnt_true, static_cast<uint32_t>(MAX_TOP_PER_ROW));
<<<<<<< HEAD
    const uint2* my_top = top_entries + static_cast<size_t>(r) * MAX_TOP_PER_ROW;

    double u0x = 0.0, u0y = 0.0, u0z = 0.0, u0w = 0.0;
    double u1x = 0.0, u1y = 0.0, u1z = 0.0, u1w = 0.0;
=======
    const uint32_t* my_top = top_cols + static_cast<size_t>(r) * MAX_TOP_PER_ROW;
    const double* qrow = Q + static_cast<size_t>(row0 + r) * D;
    const float rmx = row_max[r];
    const double shift_d = static_cast<double>(rmx);

    double u0x = 0.0, u0y = 0.0, u0z = 0.0, u0w = 0.0;
    double u1x = 0.0, u1y = 0.0, u1z = 0.0, u1w = 0.0;
    double top_sum = 0.0;
    int bad_top = 0;
>>>>>>> 6d8ec9a (v13)

    if constexpr (D_BUCKET == 0) {
        const int lh = lane & 15;
        const int hi = lane >> 4;
<<<<<<< HEAD
        const bool has0 = (lh * 4 < D_pad);
        for (uint32_t base = 0; base < cnt; base += 32) {
            const uint32_t rem = min(32u, cnt - base);
            const uint2 te = (static_cast<uint32_t>(lane) < rem) ? __ldg(my_top + base + lane) : make_uint2(0u, 0u);
            const uint32_t mc = te.x;
            const float mw = __uint_as_float(te.y);
=======
        const int d0 = lh * 4;
        const bool has0 = (d0 < D_pad);
        const double q0x = (d0 + 0 < D) ? __ldg(qrow + d0 + 0) : 0.0;
        const double q0y = (d0 + 1 < D) ? __ldg(qrow + d0 + 1) : 0.0;
        const double q0z = (d0 + 2 < D) ? __ldg(qrow + d0 + 2) : 0.0;
        const double q0w = (d0 + 3 < D) ? __ldg(qrow + d0 + 3) : 0.0;

        for (uint32_t base = 0; base < cnt; base += 32) {
            const uint32_t rem = min(32u, cnt - base);
            const uint32_t mc = (static_cast<uint32_t>(lane) < rem) ? __ldg(my_top + base + lane) : 0u;
>>>>>>> 6d8ec9a (v13)
            #pragma unroll 2
            for (uint32_t k = 0; k < rem; k += 2) {
                const bool active = (k + static_cast<uint32_t>(hi)) < rem;
                const uint32_t sidx = active ? (k + static_cast<uint32_t>(hi)) : 0u;
                const uint32_t col = __shfl_sync(0xffffffffu, mc, sidx);
<<<<<<< HEAD
                const double w = active ? static_cast<double>(__shfl_sync(0xffffffffu, mw, sidx)) : 0.0;
                if (active && has0) {
                    const float4 pv = __ldg(
                        reinterpret_cast<const float4*>(P_f32 + static_cast<size_t>(col) * D_pad) + lh);
=======
                float4 pv = {0.0f, 0.0f, 0.0f, 0.0f};
                double dot = 0.0;
                if (active && has0) {
                    pv = __ldg(reinterpret_cast<const float4*>(P_f32 + static_cast<size_t>(col) * D_pad) + lh);
                    dot = fma(q0x, static_cast<double>(pv.x),
                          fma(q0y, static_cast<double>(pv.y),
                          fma(q0z, static_cast<double>(pv.z),
                              q0w * static_cast<double>(pv.w))));
                }
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                double w_mine = 0.0;
                if (active && lh == 0) {
                    const double dd = dot - shift_d;
                    if (!(dd <= 30.0)) {
                        bad_top = 1;
                    } else {
                        w_mine = exp(dd);
                        top_sum += w_mine;
                    }
                }
                const double w = __shfl_sync(0xffffffffu, w_mine, hi << 4);
                if (active && has0) {
>>>>>>> 6d8ec9a (v13)
                    u0x = fma(w, static_cast<double>(pv.x), u0x);
                    u0y = fma(w, static_cast<double>(pv.y), u0y);
                    u0z = fma(w, static_cast<double>(pv.z), u0z);
                    u0w = fma(w, static_cast<double>(pv.w), u0w);
                }
            }
        }
        u0x += __shfl_xor_sync(0xffffffffu, u0x, 16);
        u0y += __shfl_xor_sync(0xffffffffu, u0y, 16);
        u0z += __shfl_xor_sync(0xffffffffu, u0z, 16);
        u0w += __shfl_xor_sync(0xffffffffu, u0w, 16);
<<<<<<< HEAD
    } else if constexpr (D_BUCKET == 1) {
        const bool has0 = (lane * 4 < D_pad);
        for (uint32_t base = 0; base < cnt; base += 32) {
            const uint32_t rem = min(32u, cnt - base);
            const uint2 te = (static_cast<uint32_t>(lane) < rem) ? __ldg(my_top + base + lane) : make_uint2(0u, 0u);
            const uint32_t mc = te.x;
            const float mw = __uint_as_float(te.y);
=======
        top_sum += __shfl_xor_sync(0xffffffffu, top_sum, 16);
        bad_top |= __shfl_xor_sync(0xffffffffu, bad_top, 16);
        top_sum = __shfl_sync(0xffffffffu, top_sum, 0);
        bad_top = __shfl_sync(0xffffffffu, bad_top, 0);
    } else if constexpr (D_BUCKET == 1) {
        const int d0 = lane * 4;
        const bool has0 = (d0 < D_pad);
        const double q0x = (d0 + 0 < D) ? __ldg(qrow + d0 + 0) : 0.0;
        const double q0y = (d0 + 1 < D) ? __ldg(qrow + d0 + 1) : 0.0;
        const double q0z = (d0 + 2 < D) ? __ldg(qrow + d0 + 2) : 0.0;
        const double q0w = (d0 + 3 < D) ? __ldg(qrow + d0 + 3) : 0.0;

        for (uint32_t base = 0; base < cnt; base += 32) {
            const uint32_t rem = min(32u, cnt - base);
            const uint32_t mc = (static_cast<uint32_t>(lane) < rem) ? __ldg(my_top + base + lane) : 0u;
>>>>>>> 6d8ec9a (v13)
            uint32_t k = 0;
            #pragma unroll 2
            for (; k + 1 < rem; k += 2) {
                const uint32_t col0 = __shfl_sync(0xffffffffu, mc, k);
<<<<<<< HEAD
                const double w0 = static_cast<double>(__shfl_sync(0xffffffffu, mw, k));
                const uint32_t col1 = __shfl_sync(0xffffffffu, mc, k + 1);
                const double w1 = static_cast<double>(__shfl_sync(0xffffffffu, mw, k + 1));
                if (has0) {
                    const float4 pv0 = __ldg(
                        reinterpret_cast<const float4*>(P_f32 + static_cast<size_t>(col0) * D_pad) + lane);
                    const float4 pv1 = __ldg(
                        reinterpret_cast<const float4*>(P_f32 + static_cast<size_t>(col1) * D_pad) + lane);
=======
                const uint32_t col1 = __shfl_sync(0xffffffffu, mc, k + 1);
                float4 pv0 = {0.0f, 0.0f, 0.0f, 0.0f};
                float4 pv1 = {0.0f, 0.0f, 0.0f, 0.0f};
                double dot0 = 0.0, dot1 = 0.0;
                if (has0) {
                    pv0 = __ldg(reinterpret_cast<const float4*>(P_f32 + static_cast<size_t>(col0) * D_pad) + lane);
                    pv1 = __ldg(reinterpret_cast<const float4*>(P_f32 + static_cast<size_t>(col1) * D_pad) + lane);
                    dot0 = fma(q0x, static_cast<double>(pv0.x),
                           fma(q0y, static_cast<double>(pv0.y),
                           fma(q0z, static_cast<double>(pv0.z),
                               q0w * static_cast<double>(pv0.w))));
                    dot1 = fma(q0x, static_cast<double>(pv1.x),
                           fma(q0y, static_cast<double>(pv1.y),
                           fma(q0z, static_cast<double>(pv1.z),
                               q0w * static_cast<double>(pv1.w))));
                }
                dot0 = warp_reduce_sum(dot0);
                dot1 = warp_reduce_sum(dot1);
                double w_mine = 0.0;
                if (lane == 0) {
                    const double dd = dot0 - shift_d;
                    if (!(dd <= 30.0)) bad_top = 1;
                    else { w_mine = exp(dd); top_sum += w_mine; }
                } else if (lane == 1) {
                    const double dd = dot1 - shift_d;
                    if (!(dd <= 30.0)) bad_top = 1;
                    else { w_mine = exp(dd); top_sum += w_mine; }
                }
                const double w0 = __shfl_sync(0xffffffffu, w_mine, 0);
                const double w1 = __shfl_sync(0xffffffffu, w_mine, 1);
                if (has0) {
>>>>>>> 6d8ec9a (v13)
                    u0x = fma(w0, static_cast<double>(pv0.x), u0x);
                    u0y = fma(w0, static_cast<double>(pv0.y), u0y);
                    u0z = fma(w0, static_cast<double>(pv0.z), u0z);
                    u0w = fma(w0, static_cast<double>(pv0.w), u0w);
                    u0x = fma(w1, static_cast<double>(pv1.x), u0x);
                    u0y = fma(w1, static_cast<double>(pv1.y), u0y);
                    u0z = fma(w1, static_cast<double>(pv1.z), u0z);
                    u0w = fma(w1, static_cast<double>(pv1.w), u0w);
                }
            }
            if (k < rem) {
                const uint32_t col0 = __shfl_sync(0xffffffffu, mc, k);
<<<<<<< HEAD
                const double w0 = static_cast<double>(__shfl_sync(0xffffffffu, mw, k));
                if (has0) {
                    const float4 pv0 = __ldg(
                        reinterpret_cast<const float4*>(P_f32 + static_cast<size_t>(col0) * D_pad) + lane);
=======
                float4 pv0 = {0.0f, 0.0f, 0.0f, 0.0f};
                double dot0 = 0.0;
                if (has0) {
                    pv0 = __ldg(reinterpret_cast<const float4*>(P_f32 + static_cast<size_t>(col0) * D_pad) + lane);
                    dot0 = fma(q0x, static_cast<double>(pv0.x),
                           fma(q0y, static_cast<double>(pv0.y),
                           fma(q0z, static_cast<double>(pv0.z),
                               q0w * static_cast<double>(pv0.w))));
                }
                dot0 = warp_reduce_sum(dot0);
                double w_mine = 0.0;
                if (lane == 0) {
                    const double dd = dot0 - shift_d;
                    if (!(dd <= 30.0)) bad_top = 1;
                    else { w_mine = exp(dd); top_sum += w_mine; }
                }
                const double w0 = __shfl_sync(0xffffffffu, w_mine, 0);
                if (has0) {
>>>>>>> 6d8ec9a (v13)
                    u0x = fma(w0, static_cast<double>(pv0.x), u0x);
                    u0y = fma(w0, static_cast<double>(pv0.y), u0y);
                    u0z = fma(w0, static_cast<double>(pv0.z), u0z);
                    u0w = fma(w0, static_cast<double>(pv0.w), u0w);
                }
            }
        }
<<<<<<< HEAD
    } else {
        const bool has0 = (lane * 4 < D_pad);
        const bool has1 = ((lane + 32) * 4 < D_pad);
        for (uint32_t base = 0; base < cnt; base += 32) {
            const uint32_t rem = min(32u, cnt - base);
            const uint2 te = (static_cast<uint32_t>(lane) < rem) ? __ldg(my_top + base + lane) : make_uint2(0u, 0u);
            const uint32_t mc = te.x;
            const float mw = __uint_as_float(te.y);
            for (uint32_t k = 0; k < rem; ++k) {
                const uint32_t col = __shfl_sync(0xffffffffu, mc, k);
                const double w = static_cast<double>(__shfl_sync(0xffffffffu, mw, k));
                const float4* p4 = reinterpret_cast<const float4*>(P_f32 + static_cast<size_t>(col) * D_pad);
                if (has0) {
                    const float4 pv = __ldg(p4 + lane);
                    u0x = fma(w, static_cast<double>(pv.x), u0x);
                    u0y = fma(w, static_cast<double>(pv.y), u0y);
                    u0z = fma(w, static_cast<double>(pv.z), u0z);
                    u0w = fma(w, static_cast<double>(pv.w), u0w);
                }
                if (has1) {
                    const float4 pv = __ldg(p4 + lane + 32);
                    u1x = fma(w, static_cast<double>(pv.x), u1x);
                    u1y = fma(w, static_cast<double>(pv.y), u1y);
                    u1z = fma(w, static_cast<double>(pv.z), u1z);
                    u1w = fma(w, static_cast<double>(pv.w), u1w);
                }
            }
        }
    }

    const double rs = row_sum[r];
=======
        top_sum += __shfl_xor_sync(0xffffffffu, top_sum, 1);
        bad_top |= __shfl_xor_sync(0xffffffffu, bad_top, 1);
        top_sum = __shfl_sync(0xffffffffu, top_sum, 0);
        bad_top = __shfl_sync(0xffffffffu, bad_top, 0);
    } else {
        const int d0 = lane * 4;
        const int d1 = (lane + 32) * 4;
        const bool has0 = (d0 < D_pad);
        const bool has1 = (d1 < D_pad);
        const double q0x = (d0 + 0 < D) ? __ldg(qrow + d0 + 0) : 0.0;
        const double q0y = (d0 + 1 < D) ? __ldg(qrow + d0 + 1) : 0.0;
        const double q0z = (d0 + 2 < D) ? __ldg(qrow + d0 + 2) : 0.0;
        const double q0w = (d0 + 3 < D) ? __ldg(qrow + d0 + 3) : 0.0;
        const double q1x = (d1 + 0 < D) ? __ldg(qrow + d1 + 0) : 0.0;
        const double q1y = (d1 + 1 < D) ? __ldg(qrow + d1 + 1) : 0.0;
        const double q1z = (d1 + 2 < D) ? __ldg(qrow + d1 + 2) : 0.0;
        const double q1w = (d1 + 3 < D) ? __ldg(qrow + d1 + 3) : 0.0;

        for (uint32_t base = 0; base < cnt; base += 32) {
            const uint32_t rem = min(32u, cnt - base);
            const uint32_t mc = (static_cast<uint32_t>(lane) < rem) ? __ldg(my_top + base + lane) : 0u;
            for (uint32_t k = 0; k < rem; ++k) {
                const uint32_t col = __shfl_sync(0xffffffffu, mc, k);
                const float4* p4 = reinterpret_cast<const float4*>(P_f32 + static_cast<size_t>(col) * D_pad);
                float4 pv0 = {0.0f, 0.0f, 0.0f, 0.0f};
                float4 pv1 = {0.0f, 0.0f, 0.0f, 0.0f};
                double dot = 0.0;
                if (has0) {
                    pv0 = __ldg(p4 + lane);
                    dot = fma(q0x, static_cast<double>(pv0.x),
                          fma(q0y, static_cast<double>(pv0.y),
                          fma(q0z, static_cast<double>(pv0.z),
                              fma(q0w, static_cast<double>(pv0.w), dot))));
                }
                if (has1) {
                    pv1 = __ldg(p4 + lane + 32);
                    dot = fma(q1x, static_cast<double>(pv1.x),
                          fma(q1y, static_cast<double>(pv1.y),
                          fma(q1z, static_cast<double>(pv1.z),
                              fma(q1w, static_cast<double>(pv1.w), dot))));
                }
                dot = warp_reduce_sum(dot);
                double w_mine = 0.0;
                if (lane == 0) {
                    const double dd = dot - shift_d;
                    if (!(dd <= 30.0)) bad_top = 1;
                    else { w_mine = exp(dd); top_sum += w_mine; }
                }
                const double w = __shfl_sync(0xffffffffu, w_mine, 0);
                if (has0) {
                    u0x = fma(w, static_cast<double>(pv0.x), u0x);
                    u0y = fma(w, static_cast<double>(pv0.y), u0y);
                    u0z = fma(w, static_cast<double>(pv0.z), u0z);
                    u0w = fma(w, static_cast<double>(pv0.w), u0w);
                }
                if (has1) {
                    u1x = fma(w, static_cast<double>(pv1.x), u1x);
                    u1y = fma(w, static_cast<double>(pv1.y), u1y);
                    u1z = fma(w, static_cast<double>(pv1.z), u1z);
                    u1w = fma(w, static_cast<double>(pv1.w), u1w);
                }
            }
        }
        top_sum = __shfl_sync(0xffffffffu, top_sum, 0);
        bad_top = __shfl_sync(0xffffffffu, bad_top, 0);
    }

    const double ts = tail_sum[r];
    const double rs = top_sum + ts;
>>>>>>> 6d8ec9a (v13)
    const double inv_rs = (rs > 0.0) ? (1.0 / rs) : 0.0;
    const float4* ut4 = reinterpret_cast<const float4*>(U_tail + static_cast<size_t>(r) * D_pad);
    double acc = 0.0;
    if constexpr (D_BUCKET == 0) {
        const int lh = lane & 15;
        if ((lane >> 4) == 0 && lh * 4 < D_pad) {
            const float4 ut = __ldg(ut4 + lh);
            const int d0 = lh * 4;
            if (d0 + 0 < D) { double v = (u0x + tail_scale * static_cast<double>(ut.x)) * inv_rs; acc = fma(v, v, acc); }
            if (d0 + 1 < D) { double v = (u0y + tail_scale * static_cast<double>(ut.y)) * inv_rs; acc = fma(v, v, acc); }
            if (d0 + 2 < D) { double v = (u0z + tail_scale * static_cast<double>(ut.z)) * inv_rs; acc = fma(v, v, acc); }
            if (d0 + 3 < D) { double v = (u0w + tail_scale * static_cast<double>(ut.w)) * inv_rs; acc = fma(v, v, acc); }
        }
    } else {
        if (lane * 4 < D_pad) {
            const float4 ut = __ldg(ut4 + lane);
            const int d0 = lane * 4;
            if (d0 + 0 < D) { double v = (u0x + tail_scale * static_cast<double>(ut.x)) * inv_rs; acc = fma(v, v, acc); }
            if (d0 + 1 < D) { double v = (u0y + tail_scale * static_cast<double>(ut.y)) * inv_rs; acc = fma(v, v, acc); }
            if (d0 + 2 < D) { double v = (u0z + tail_scale * static_cast<double>(ut.z)) * inv_rs; acc = fma(v, v, acc); }
            if (d0 + 3 < D) { double v = (u0w + tail_scale * static_cast<double>(ut.w)) * inv_rs; acc = fma(v, v, acc); }
        }
        if constexpr (D_BUCKET == 2) {
            if ((lane + 32) * 4 < D_pad) {
                const float4 ut = __ldg(ut4 + lane + 32);
                const int d0 = (lane + 32) * 4;
                if (d0 + 0 < D) { double v = (u1x + tail_scale * static_cast<double>(ut.x)) * inv_rs; acc = fma(v, v, acc); }
                if (d0 + 1 < D) { double v = (u1y + tail_scale * static_cast<double>(ut.y)) * inv_rs; acc = fma(v, v, acc); }
                if (d0 + 2 < D) { double v = (u1z + tail_scale * static_cast<double>(ut.z)) * inv_rs; acc = fma(v, v, acc); }
                if (d0 + 3 < D) { double v = (u1w + tail_scale * static_cast<double>(ut.w)) * inv_rs; acc = fma(v, v, acc); }
            }
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        energy[r] = acc;
        if (!isfinite(acc)) {
            atomicExch(&sm_badf, 1);
        } else {
            sm_emax[wid] = fabs(acc);
        }
        const bool top_trunc = (cnt_true > static_cast<uint32_t>(MAX_TOP_PER_ROW));
<<<<<<< HEAD
        const double tf = tail_frac[r];
        const float rmx = row_max[r];
=======
        const double tf = (rs > 0.0) ? (ts / rs) : 0.0;
>>>>>>> 6d8ec9a (v13)
        const double unorm = sqrt(fmax(acc, 0.0));
        const double rs_safe = (rs > 1e-300) ? rs : 1e-300;
        const double drop_frac = drop_bound[r] * (1.0 + score_fac) / rs_safe;
        const double tol = 1e-6 + 1e-5 * acc;
        const double drop_db = drop_frac * (max_p_norm + 2.0 * unorm);
        const double drop_err = 2.0 * unorm * drop_db + drop_db * drop_db;
        const bool bad_drop = !(drop_err <= 0.5 * tol);
        const bool bad_tail = (tf > 0.35);
        const bool bad_sulp = !(fabsf(rmx) <= 140.0f);
        const bool bad_cancel = (unorm < 0.05 * max_p_norm && tf > 0.01) ||
                                (acc < 1e-4 && max_p_norm > 0.1);
        const bool bad_state = !(rs > 0.0) || !isfinite(rs) || !isfinite(acc) || !isfinite(tf);
<<<<<<< HEAD
        if (bad_state || top_trunc || bad_drop || bad_tail || bad_sulp || bad_cancel) {
=======
        if (bad_state || bad_top || top_trunc || bad_drop || bad_tail || bad_sulp || bad_cancel) {
>>>>>>> 6d8ec9a (v13)
            int pos = atomicAdd(&flags->flag_cnt, 1);
            if (pos < N_total) flag_idx[pos] = row0 + r;
        }
    }
    }  // r < bs

    __syncthreads();
    if (threadIdx.x == 0) {
        double bmax = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) bmax = fmax(bmax, sm_emax[w]);
        if (bmax > 0.0) atomicMaxDoublePos(&flags->max_energy, bmax);
        if (sm_badf) atomicExch(&flags->energy_nonfinite, 1);
    }
}

// -----------------------------------------------------------------------------
// Engine 2: Exact FP64 Row-Softmax and Row Squared-Norm + Stats
// -----------------------------------------------------------------------------
__global__ void row_softmax_f64_kernel(double* __restrict__ S, int rows, int N) {
    int r = blockIdx.x;
    if (r >= rows) return;
    double* row = S + static_cast<size_t>(r) * N;
    const bool d2_ok = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(S) & 15u) == 0);
    const int n2 = N >> 1;

    double local_max = -INFINITY;
    if (d2_ok) {
        const double2* row2 = reinterpret_cast<const double2*>(row);
        for (int j = threadIdx.x; j < n2; j += blockDim.x) {
            double2 v = row2[j];
            local_max = fmax(local_max, fmax(v.x, v.y));
        }
    } else {
        for (int j = threadIdx.x; j < N; j += blockDim.x) {
            local_max = fmax(local_max, row[j]);
        }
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
    if (d2_ok) {
        double2* row2 = reinterpret_cast<double2*>(row);
        for (int j = threadIdx.x; j < n2; j += blockDim.x) {
            double2 v = row2[j];
            double2 e;
            e.x = exp(v.x - row_max);
            e.y = exp(v.y - row_max);
            row2[j] = e;
            local_sum += e.x + e.y;
        }
    } else {
        for (int j = threadIdx.x; j < N; j += blockDim.x) {
            double e = exp(row[j] - row_max);
            row[j] = e;
            local_sum += e;
        }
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

    if (d2_ok) {
        double2* row2 = reinterpret_cast<double2*>(row);
        for (int j = threadIdx.x; j < n2; j += blockDim.x) {
            double2 v = row2[j];
            v.x *= inv_denom;
            v.y *= inv_denom;
            row2[j] = v;
        }
    } else {
        for (int j = threadIdx.x; j < N; j += blockDim.x) {
            row[j] *= inv_denom;
        }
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
    if (((D & 1) == 0) && ((reinterpret_cast<uintptr_t>(U) & 15u) == 0)) {
        const double2* row2 = reinterpret_cast<const double2*>(row);
        const int d2 = D >> 1;
        for (int d = threadIdx.x; d < d2; d += blockDim.x) {
            double2 v = __ldg(row2 + d);
            acc = fma(v.x, v.x, acc);
            acc = fma(v.y, v.y, acc);
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            double v = __ldg(row + d);
            acc = fma(v, v, acc);
        }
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
    const size_t tid_g = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    const size_t stride_g = static_cast<size_t>(gridDim.x) * blockDim.x;
    double lmax_p = 0.0;
    int lfin = 1;
    if ((reinterpret_cast<uintptr_t>(P) & 15u) == 0) {
        const size_t p2 = p_elems >> 1;
        const double2* P2 = reinterpret_cast<const double2*>(P);
        for (size_t i = tid_g; i < p2; i += stride_g) {
            const double2 v = __ldg(P2 + i);
            if (!isfinite(v.x) || !isfinite(v.y)) {
                lfin = 0;
            } else {
                lmax_p = fmax(lmax_p, fmax(fabs(v.x), fabs(v.y)));
            }
        }
        if ((p_elems & 1u) && tid_g == 0) {
            const double v = __ldg(P + p_elems - 1);
            if (!isfinite(v)) lfin = 0;
            else lmax_p = fmax(lmax_p, fabs(v));
        }
    } else {
        for (size_t i = tid_g; i < p_elems; i += stride_g) {
            const double v = __ldg(P + i);
            if (!isfinite(v)) lfin = 0;
            else lmax_p = fmax(lmax_p, fabs(v));
        }
    }
    double lmax_e = 0.0;
    if ((reinterpret_cast<uintptr_t>(energy) & 15u) == 0) {
        const int n2 = N >> 1;
        const double2* E2 = reinterpret_cast<const double2*>(energy);
        for (int i = static_cast<int>(tid_g); i < n2; i += static_cast<int>(stride_g)) {
            const double2 v = __ldg(E2 + i);
            if (!isfinite(v.x) || !isfinite(v.y)) {
                lfin = 0;
            } else {
                lmax_e = fmax(lmax_e, fmax(fabs(v.x), fabs(v.y)));
            }
        }
        if ((N & 1) && tid_g == 0) {
            const double v = __ldg(energy + N - 1);
            if (!isfinite(v)) lfin = 0;
            else lmax_e = fmax(lmax_e, fabs(v));
        }
    } else {
        for (int i = static_cast<int>(tid_g); i < N; i += static_cast<int>(stride_g)) {
            const double v = __ldg(energy + i);
            if (!isfinite(v)) lfin = 0;
            else lmax_e = fmax(lmax_e, fabs(v));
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
    const bool c16_ok = ((reinterpret_cast<uintptr_t>(coords) & 15u) == 0);
    const longlong2* coords2 = reinterpret_cast<const longlong2*>(coords);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < N;
         i += gridDim.x * blockDim.x) {
        int64_t r, c;
        if (c16_ok) {
            const longlong2 rc = __ldg(coords2 + i);
            r = rc.x;
            c = rc.y;
        } else {
            r = __ldg(coords + 2 * static_cast<size_t>(i));
            c = __ldg(coords + 2 * static_cast<size_t>(i) + 1);
        }
        uint64_t idx = static_cast<uint64_t>(r * W64 + c);
        double val = __ldg(energy + i);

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

// Non-destructive hash-table apply restricted to a global row range of the
// full-grid FP32 buffer (used by the time-skewed path, whose panels live in the
// same toroidal buffer as the whole grid).
__global__ void apply_ht_to_grid32_rows_kernel(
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
        uint64_t k = g_keys[s];
        if (k != EMPTY_KEY) {
            int64_t gr = static_cast<int64_t>(k) / W;
            if (gr >= row_begin && gr < row_end) {
                grid32[k] = static_cast<float>(static_cast<double>(grid32[k]) + g_vals[s]);
            }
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
    const bool c16_ok = ((reinterpret_cast<uintptr_t>(coords) & 15u) == 0);
    const longlong2* coords2 = reinterpret_cast<const longlong2*>(coords);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < N;
         i += gridDim.x * blockDim.x) {
        int64_t r, c;
        if (c16_ok) {
            const longlong2 rc = __ldg(coords2 + i);
            r = rc.x;
            c = rc.y;
        } else {
            r = __ldg(coords + 2 * static_cast<size_t>(i));
            c = __ldg(coords + 2 * static_cast<size_t>(i) + 1);
        }
        uint64_t idx = static_cast<uint64_t>(r * W64 + c);
        double val = __ldg(energy + i);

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

__global__ void init_ht_kernel(uint64_t* __restrict__ keys, double* __restrict__ vals, size_t cap) {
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
    if (x >= 0 && x < n) return x;
    if (x >= -n && x < 2 * n) return (x < 0) ? (x + n) : (x - n);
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
    float c6p,
    float c7p,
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
            smem[0][lr][tx] = __ldg(in + static_cast<size_t>(r0 - K + lr) * W + (c0 - K + tx));
        }
    } else {
        int gc = wrap_idx(c0 - K + tx, W);
        for (int lr = ty; lr < TH; lr += BY) {
            int gr = wrap_idx(r0 - K + lr, H);
            smem[0][lr][tx] = __ldg(in + static_cast<size_t>(gr) * W + gc);
        }
    }
    __syncthreads();

    const float c0_m4a = c0p - 4.0f * a;
    #pragma unroll
    for (int s = 1; s <= K; ++s) {
        const int cur_b = (s - 1) & 1;
        const int nxt_b = s & 1;
        if (tx >= s && tx < TW - s) {
            const int n_act = TH - 2 * s;
            const int r_per = (n_act + BY - 1) / BY;
            int rs = s + ty * r_per;
            int re = min(TH - s, rs + r_per);
            if (rs < re) {
                float up = smem[cur_b][rs - 1][tx];
                float c = smem[cur_b][rs][tx];
                #pragma unroll 4
                for (int lr = rs; lr < re; ++lr) {
                    float dn = smem[cur_b][lr + 1][tx];
                    float nbr = up + dn + smem[cur_b][lr][tx - 1] + smem[cur_b][lr][tx + 1];
                    float x2 = c * c;
                    float x4 = x2 * x2;
                    float x8 = x4 * x4;
                    float p01 = fmaf(x2, c1p, c0_m4a);
                    float p23 = fmaf(x2, c3p, c2p);
                    float p45 = fmaf(x2, c5p, c4p);
                    float p67 = fmaf(x2, c7p, c6p);
                    float p03 = fmaf(x4, p23, p01);
                    float p47 = fmaf(x4, p67, p45);
                    float p = fmaf(x8, p47, p03);
                    float res = fmaf(a, nbr, fmaf(c, p, c));
                    if (fabsf(c) > 1.5f) {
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

// Time-skewed row-range variant of the register-sliding temporal-blocked kernel.
template <int BH, int BW, int K, int BY>
__global__ void stencil_tb_f32_range_kernel(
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
    float c6p,
    float c7p,
    float dt_f,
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
        for (int lr = ty; lr < TH; lr += BY) {
            smem[0][lr][tx] = __ldg(in + static_cast<size_t>(g_row0 - K + lr) * W + (c0 - K + tx));
        }
    } else {
        const int gc = wrap_idx(c0 - K + tx, W);
        for (int lr = ty; lr < TH; lr += BY) {
            const int gr = wrap_idx(g_row0 - K + lr, H);
            smem[0][lr][tx] = __ldg(in + static_cast<size_t>(gr) * W + gc);
        }
    }
    __syncthreads();

    const float c0_m4a = c0p - 4.0f * a;
    #pragma unroll
    for (int s = 1; s <= K; ++s) {
        const int cur_b = (s - 1) & 1;
        const int nxt_b = s & 1;
        if (tx >= s && tx < TW - s) {
            const int n_act = TH - 2 * s;
            const int r_per = (n_act + BY - 1) / BY;
            int rs = s + ty * r_per;
            int re = min(TH - s, rs + r_per);
            if (rs < re) {
                float up = smem[cur_b][rs - 1][tx];
                float c = smem[cur_b][rs][tx];
                #pragma unroll 4
                for (int lr = rs; lr < re; ++lr) {
                    float dn = smem[cur_b][lr + 1][tx];
                    float nbr = up + dn + smem[cur_b][lr][tx - 1] + smem[cur_b][lr][tx + 1];
                    float x2 = c * c;
                    float x4 = x2 * x2;
                    float x8 = x4 * x4;
                    float p01 = fmaf(x2, c1p, c0_m4a);
                    float p23 = fmaf(x2, c3p, c2p);
                    float p45 = fmaf(x2, c5p, c4p);
                    float p67 = fmaf(x2, c7p, c6p);
                    float p03 = fmaf(x4, p23, p01);
                    float p47 = fmaf(x4, p67, p45);
                    float p = fmaf(x8, p47, p03);
                    float res = fmaf(a, nbr, fmaf(c, p, c));
                    if (fabsf(c) > 1.5f) {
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

struct StencilF32Coefs {
    float a, c0p, c1p, c2p, c3p, c4p, c5p, c6p, c7p, dt_f;
};

// Degree-15 odd fit of g(c) = -0.1*tanh(c)+0.05*sin(c) on [-1.5, 1.5]
// with exact linear term at 0 (max error ~1.5e-7); values outside that range
// use the exact-ish cold path.
static inline StencilF32Coefs make_stencil_coefs(double dt) {
    StencilF32Coefs cf;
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

void launch_stencil_f32(float* d0, float* d1, int H, int W, int steps, double dt, cudaStream_t stream, float*& out_ptr) {
    const StencilF32Coefs cf = make_stencil_coefs(dt);

    dim3 block(128, 4);
    float* cur = d0;
    float* nxt = d1;
    int rem = steps;
    while (rem > 0) {
        if (rem >= 8) {
            constexpr int BH = 32, BW = 112;
            dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
            stencil_tb_f32_reg_kernel<BH, BW, 8, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, cf.a, cf.c0p, cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f);
            rem -= 8;
        } else if (rem >= 6) {
            constexpr int BH = 32, BW = 116;
            dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
            stencil_tb_f32_reg_kernel<BH, BW, 6, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, cf.a, cf.c0p, cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f);
            rem -= 6;
        } else if (rem >= 4) {
            constexpr int BH = 32, BW = 120;
            dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
            stencil_tb_f32_reg_kernel<BH, BW, 4, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, cf.a, cf.c0p, cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f);
            rem -= 4;
        } else if (rem >= 2) {
            constexpr int BH = 32, BW = 124;
            dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
            stencil_tb_f32_reg_kernel<BH, BW, 2, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, cf.a, cf.c0p, cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f);
            rem -= 2;
        } else {
            constexpr int BH = 32, BW = 126;
            dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
            stencil_tb_f32_reg_kernel<BH, BW, 1, 4><<<grid, block, 0, stream>>>(cur, nxt, H, W, cf.a, cf.c0p, cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f);
            rem -= 1;
        }
        std::swap(cur, nxt);
    }
    out_ptr = cur;
}

// -----------------------------------------------------------------------------
// Time-skewed panel launchers (zero-redundancy banding).
//
// The horizon is decomposed into non-decreasing super-steps
// k_0 <= k_1 <= ... <= k_{M-1}, sum k_m = steps, with the remainder piece(s)
// FIRST and (steps/8) pieces of K=8 afterwards.  The monotone size ordering is
// what makes the panel skew safe: a panel that runs ahead of its neighbour
// writes, at super-step m+1, only rows >= t_m + 2*k_m, i.e. strictly above the
// rows its neighbour still needs from time t_m (it needs [t_m, t_m+2*k_m)).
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

// Buffer parity after M super-steps: step 0 reads buf0 and writes buf1, so the
// final grid lives in buf1 for odd M and in buf0 for even M (M = super-steps,
// NOT steps).
static inline float* skew_final_buf(float* b0, float* b1, int steps) {
    return (skew_superstep_count(steps) & 1) ? b1 : b0;
}

static void launch_stencil_range_step(const float* in, float* out, int H, int W,
                                      int row_lo, int n_rows, int k,
                                      const StencilF32Coefs& cf, cudaStream_t stream) {
    if (n_rows <= 0) return;
    constexpr int RBH = 32;
    const int ny = (n_rows + RBH - 1) / RBH;
    dim3 block(128, 4);
    if (k >= 8) {
        constexpr int BW = 112;
        dim3 grid((W + BW - 1) / BW, ny);
        stencil_tb_f32_range_kernel<RBH, BW, 8, 4><<<grid, block, 0, stream>>>(
            in, out, H, W, cf.a, cf.c0p, cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f,
            row_lo, n_rows);
    } else if (k >= 6) {
        constexpr int BW = 116;
        dim3 grid((W + BW - 1) / BW, ny);
        stencil_tb_f32_range_kernel<RBH, BW, 6, 4><<<grid, block, 0, stream>>>(
            in, out, H, W, cf.a, cf.c0p, cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f,
            row_lo, n_rows);
    } else if (k >= 4) {
        constexpr int BW = 120;
        dim3 grid((W + BW - 1) / BW, ny);
        stencil_tb_f32_range_kernel<RBH, BW, 4, 4><<<grid, block, 0, stream>>>(
            in, out, H, W, cf.a, cf.c0p, cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f,
            row_lo, n_rows);
    } else if (k >= 2) {
        constexpr int BW = 124;
        dim3 grid((W + BW - 1) / BW, ny);
        stencil_tb_f32_range_kernel<RBH, BW, 2, 4><<<grid, block, 0, stream>>>(
            in, out, H, W, cf.a, cf.c0p, cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f,
            row_lo, n_rows);
    } else {
        constexpr int BW = 126;
        dim3 grid((W + BW - 1) / BW, ny);
        stencil_tb_f32_range_kernel<RBH, BW, 1, 4><<<grid, block, 0, stream>>>(
            in, out, H, W, cf.a, cf.c0p, cf.c1p, cf.c2p, cf.c3p, cf.c4p, cf.c5p, cf.c6p, cf.c7p, cf.dt_f,
            row_lo, n_rows);
    }
}

enum SkewPanelKind {
    SKEW_CONE = 0,   // rows [base + t, base + width - t)      (band-0 triangle)
    SKEW_PARA = 1,   // rows [base - t, base + width - t)      (middle parallelogram)
    SKEW_WRAP = 2,   // rows [-t, t) modulo H                  (wrap-around triangle)
};

// Runs one panel's whole horizon (M super-steps) on `stream`.  Panels share the
// ping-pong buffers, so every panel must be driven with the same super-step
// sequence (guaranteed by construction) and must start from buf0.
static void launch_stencil_f32_skew(float* buf0, float* buf1, int H, int W, int steps,
                                    const StencilF32Coefs& cf, int kind, int base, int width,
                                    cudaStream_t stream) {
    if (steps <= 0) return;
    int rem_p[2];
    const int nrem = skew_rem_pieces(steps & 7, rem_p);
    const int n8 = steps / 8;
    const int n_super = nrem + n8;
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
// Fused exact-FP64 FlashAttention for D <= 64.
//
// The production Engine 1 / Engine 2 paths materialise the full N x N score
// matrix (2 x N^2 x 4 bytes for S_hi/S_lo, or 8 x N^2 bytes for FP64) in HBM.
// For D <= 64 the whole attention can instead be computed block-by-block with
// ZERO N x N traffic:
//
//   T[i,j] = P_i^T M P_j            (raw dot product, NO 1/sqrt(D) folded in)
//   S[i,j] = T[i,j] / sqrt(D)       (correctly rounded: Markstein div-by-sqrt)
//   A[i,:] = softmax(S[i,:])
//   U[i,:] = sum_j A[i,j] P_j       (computed as sum_j w_ij P_j, then /lsum)
//   energy[i] = ||U[i,:]||^2
//
// Two exact variants are provided:
//   * SHIFT  : single pass, all weights are exp(S - m_i) with a Cauchy-Schwarz
//              upper bound m_i = ||V_i|| * max_j||P_j|| / sqrt(D).  Usable
//              whenever the guaranteed gap 2*m_i <= 600, i.e. no weight can
//              overflow/underflow.  No rescaling, no running max.
//   * ONLINE : classic online-softmax (running row max + accumulator rescale).
//              Used when the SHIFT bound is too loose (gap > 600) or when the
//              per-row prep pass would cost more than it saves (small N).
// -----------------------------------------------------------------------------

// Correctly rounded v / sqrtD via Markstein's division-by-convergence theorem
// (valid for any v, b when rinv is the (near-)correctly rounded 1/sqrtD).
// Branchless: for any finite v the correction term is well scaled (|q0| <= |v|)
// and the result stays correctly rounded; inf/NaN propagate as they should.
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

__global__ void flash_prep_init_kernel(FlashPrep* __restrict__ pr) {
    pr->gmax = 0.0;
    pr->flag = 0;
}

// max_j ||P_j||_2 (one warp iterates whole rows) + finiteness screen.
__global__ void flash_knorm_kernel(
    const double* __restrict__ K, int N, int D, FlashPrep* __restrict__ pr) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarp = blockDim.x >> 5;
    const int gid = blockIdx.x * nwarp + wid;
    const int stride = gridDim.x * nwarp;
    const bool vec2 = ((D & 1) == 0) && ((reinterpret_cast<uintptr_t>(K) & 15u) == 0);
    const int d2 = D >> 1;
    double lmax = 0.0;
    int lfin = 1;
    for (int j = gid; j < N; j += stride) {
        const double* row = K + static_cast<size_t>(j) * D;
        double s = 0.0;
        if (vec2) {
            const double2* row2 = reinterpret_cast<const double2*>(row);
            for (int d = lane; d < d2; d += 32) {
                const double2 v = __ldg(row2 + d);
                if (!isfinite(v.x) || !isfinite(v.y)) lfin = 0;
                s = fma(v.x, v.x, s);
                s = fma(v.y, v.y, s);
            }
        } else {
            for (int d = lane; d < D; d += 32) {
                const double v = __ldg(row + d);
                if (!isfinite(v)) lfin = 0;
                s = fma(v, v, s);
            }
        }
        s = warp_reduce_sum(s);
        if (!isfinite(s)) lfin = 0;
        if (lane == 0) lmax = fmax(lmax, sqrt(s));
    }
    if (!__all_sync(0xffffffffu, lfin)) {
        if (lane == 0) atomicOr(&pr->flag, 2);
        lmax = 0.0;
    }
    __shared__ double sm[32];
    if (lane == 0) sm[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarp) ? sm[lane] : 0.0;
        v = warp_reduce_max(v);
        if (lane == 0 && v > 0.0) atomicMaxDoublePos(&pr->gmax, v);
    }
}

// Per-row Cauchy-Schwarz shift m_i = ||V_i|| / sqrt(D) * max_j ||P_j||.
__global__ void flash_rowshift_kernel(
    const double* __restrict__ Vq, int N, int D, double sroot,
    double* __restrict__ shift, FlashPrep* __restrict__ pr) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarp = blockDim.x >> 5;
    const int gid = blockIdx.x * nwarp + wid;
    const int stride = gridDim.x * nwarp;
    const double gmax = pr->gmax;
    const int bad = pr->flag & 2;
    const bool gok = bad == 0 && isfinite(gmax);
    const bool vec2 = ((D & 1) == 0) && ((reinterpret_cast<uintptr_t>(Vq) & 15u) == 0);
    const int d2 = D >> 1;
    for (int i = gid; i < N; i += stride) {
        const double* row = Vq + static_cast<size_t>(i) * D;
        double s = 0.0;
        int lfin = 1;
        if (vec2) {
            const double2* row2 = reinterpret_cast<const double2*>(row);
            for (int d = lane; d < d2; d += 32) {
                const double2 v = __ldg(row2 + d);
                if (!isfinite(v.x) || !isfinite(v.y)) lfin = 0;
                s = fma(v.x, v.x, s);
                s = fma(v.y, v.y, s);
            }
        } else {
            for (int d = lane; d < D; d += 32) {
                const double v = __ldg(row + d);
                if (!isfinite(v)) lfin = 0;
                s = fma(v, v, s);
            }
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
            }
            return;
        }
        if (!(2.0 * m <= 600.0)) {
            if (lane == 0) {
                shift[i] = 0.0;
                atomicOr(&pr->flag, 1);
            }
            continue;
        }
        if (lane == 0) shift[i] = m;
    }
}

// BM queries per block, BN keys per tile; T phase thread tile TRT x TCT,
// U phase thread tile TRU x TCU (one U quad per thread).
// Key groups and d groups are interleaved (stride NK resp. NQD) so that every
// shared-memory access in the hot loops is bank-conflict free:
//   T[i,j] with j = kg + b*NK        U[i,d] with d = uqd + b*NQD
// DSTATIC != 0 pins D at compile time (full unroll of the dot-product loop).
template <int DMAX, int BM, int BN, int TRT, int TCT, int TRU, int TCU, bool ONLINE,
          int DSTATIC>
__global__ void __launch_bounds__((BM / TRT) * (BN / TCT)) attn_flash_kernel(
    const double* __restrict__ Vq,
    const double* __restrict__ Kg,
    int N,
    int Drt,
    double sroot,
    double rinv,
    const double* __restrict__ shift,
    double* __restrict__ energy) {
    constexpr int TPB = (BM / TRT) * (BN / TCT);
    constexpr int NK = BN / TCT;
    constexpr int LDV = DMAX + 1;
    constexpr int LDK = DMAX + 1;
    constexpr int LDW = BN + 1;
    constexpr int NQD = DMAX / TCU;
    constexpr int NQG = BM / TRU;
    static_assert(NQG * NQD <= TPB, "U phase tiling must fit one thread pass");
    const int D = (DSTATIC > 0) ? DSTATIC : Drt;

    extern __shared__ double smem_f[];
    double* Vs = smem_f;               // BM * LDV
    double* Ks = Vs + BM * LDV;        // BN * LDK
    double* Ws = Ks + BN * LDK;        // BM * LDW
    double* lsm = Ws + BM * LDW;       // BM
    double* alf = lsm + BM;            // BM
    double* esm = alf + BM;            // BM

    const int tid = threadIdx.x;
    const int q0 = blockIdx.x * BM;
    const int ntile = (N + BN - 1) / BN;

    if (tid < BM) esm[tid] = 0.0;

    const int nvec = D >> 2;
    const bool vec_ok = ((D & 3) == 0) && nvec > 0;

    // Query tile (zero padded past D / past N).
    if (vec_ok && q0 + BM <= N) {
        const int tot = BM * nvec;
        for (int idx = tid; idx < tot; idx += TPB) {
            const int r = idx / nvec;
            const int c = (idx - r * nvec) << 2;
            const double4 v = *reinterpret_cast<const double4*>(
                Vq + static_cast<size_t>(q0 + r) * D + c);
            double* o = Vs + r * LDV + c;
            o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
        }
    } else {
        for (int idx = tid; idx < BM * DMAX; idx += TPB) {
            const int r = idx / DMAX;
            const int d = idx - r * DMAX;
            const int i = q0 + r;
            double v = 0.0;
            if (i < N && d < D) v = Vq[static_cast<size_t>(i) * D + d];
            Vs[r * LDV + d] = v;
        }
    }
    // Key pad columns [D, DMAX) are read by the U phase as valid columns and
    // are never overwritten, so zero them once per block.
    if (DMAX > D) {
        const int npad = DMAX - D;
        const int npad_nz = (npad > 0) ? npad : 1;
        for (int idx = tid; idx < BN * npad_nz; idx += TPB) {
            const int r = idx / npad_nz;
            const int c = idx - r * npad_nz;
            Ks[r * LDK + D + c] = 0.0;
        }
    }

    const int kg = tid % NK;
    const int qg = tid / NK;
    const int i0 = qg * TRT;
    double* wrow = Ws + i0 * LDW;

    // One U quad per thread: rows [ui0, ui0+TRU), d in {uqd + b*NQD}.
    const bool uact = tid < NQG * NQD;
    const int uqg = NQD ? tid / NQD : 0;
    const int uqd = NQD ? tid % NQD : 0;
    const int ui0 = uqg * TRU;

    double mshift[TRT];
    if (!ONLINE) {
        #pragma unroll
        for (int r = 0; r < TRT; ++r) {
            const int i = q0 + i0 + r;
            mshift[r] = (i < N) ? shift[i] : 0.0;
        }
    }
    double mo[TRT];
    double lr[TRT];
    #pragma unroll
    for (int r = 0; r < TRT; ++r) {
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
        __syncthreads();  // previous tile's Ws/Ks reads finished
        {
            if (vec_ok && jb + BN <= N) {
                const int tot = BN * nvec;
                for (int idx = tid; idx < tot; idx += TPB) {
                    const int r = idx / nvec;
                    const int c = (idx - r * nvec) << 2;
                    const double4 v = *reinterpret_cast<const double4*>(
                        Kg + (static_cast<size_t>(jb) + r) * D + c);
                    double* o = Ks + r * LDK + c;
                    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
                }
            } else {
                for (int idx = tid; idx < BN * DMAX; idx += TPB) {
                    const int r = idx / DMAX;
                    const int d = idx - r * DMAX;
                    const int j = jb + r;
                    double v = 0.0;
                    if (j < N && d < D) v = Kg[static_cast<size_t>(j) * D + d];
                    Ks[r * LDK + d] = v;
                }
            }
        }
        __syncthreads();

        // ---- raw T tile in registers
        double acc[TRT][TCT];
        #pragma unroll
        for (int a = 0; a < TRT; ++a)
            #pragma unroll
            for (int b = 0; b < TCT; ++b) acc[a][b] = 0.0;
        {
            const double* vptr = Vs + i0 * LDV;
            const double* kptr = Ks + kg * LDK;
            #pragma unroll 16
            for (int d = 0; d < D; ++d) {
                double vv[TRT];
                double pp[TCT];
                #pragma unroll
                for (int a = 0; a < TRT; ++a) vv[a] = vptr[a * LDV + d];
                #pragma unroll
                for (int b = 0; b < TCT; ++b) pp[b] = kptr[b * NK * LDK + d];
                #pragma unroll
                for (int a = 0; a < TRT; ++a)
                    #pragma unroll
                    for (int b = 0; b < TCT; ++b) acc[a][b] += vv[a] * pp[b];
            }
        }

        // ---- S = T / sqrtD (correctly rounded), masked past N
        bool jok[TCT];
        #pragma unroll
        for (int b = 0; b < TCT; ++b) jok[b] = (jb + kg + b * NK) < N;
        #pragma unroll
        for (int a = 0; a < TRT; ++a)
            #pragma unroll
            for (int b = 0; b < TCT; ++b)
                acc[a][b] = jok[b] ? lf_div_sqrtd(acc[a][b], sroot, rinv) : -INFINITY;

        // ---- row max / shift, then weights
        double mrow[TRT];
        if (ONLINE) {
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

        // ---- U accumulation over this key tile
        if (uact) {
            if (ONLINE) {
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
                double wv[TRU];
                double pv[TCU];
                #pragma unroll
                for (int a = 0; a < TRU; ++a) wv[a] = uw[a * LDW + j];
                #pragma unroll
                for (int b = 0; b < TCU; ++b) pv[b] = uk[j * LDK + b * NQD];
                #pragma unroll
                for (int a = 0; a < TRU; ++a)
                    #pragma unroll
                    for (int b = 0; b < TCU; ++b) ou[a][b] += wv[a] * pv[b];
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
                    e += v * v;
                }
            }
            atomicAdd(&esm[ui0 + a], e);
        }
    }
    __syncthreads();
    if (tid < BM) {
        if (q0 + tid < N) energy[q0 + tid] = esm[tid];
    }
}

template <int DMAX, int BM, int BN, int TRT, int TCT, int TRU, int TCU, bool ONLINE,
          int DSTATIC>
int flash_launch_tpl(
    const double* d_v, const double* d_k, int N, int D, double sroot, double rinv,
    const double* d_shift, double* d_energy, cudaStream_t st) {
    constexpr int TPB = (BM / TRT) * (BN / TCT);
    constexpr int LDV = DMAX + 1;
    constexpr int LDK = DMAX + 1;
    constexpr int LDW = BN + 1;
    const size_t smem_n = static_cast<size_t>(BM * LDV + BN * LDK + BM * LDW + 3 * BM);
    const size_t smem_b = smem_n * sizeof(double);
    static int attr_ok = 0;
    static int attr_err = 0;
    if (!attr_ok && smem_b > 48 * 1024) {
        cudaError_t e1 = cudaFuncSetAttribute(
            (const void*)attn_flash_kernel<DMAX, BM, BN, TRT, TCT, TRU, TCU, ONLINE, DSTATIC>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
        cudaError_t e2 = cudaFuncSetAttribute(
            (const void*)attn_flash_kernel<DMAX, BM, BN, TRT, TCT, TRU, TCU, ONLINE, DSTATIC>,
            cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            attr_err = 1;
            std::fprintf(stderr, "flash: smem attr failed (%zu bytes): %s / %s\n",
                         smem_b, cudaGetErrorString(e1), cudaGetErrorString(e2));
            return -1;
        }
        attr_ok = 1;
    }
    if (attr_err) return -1;
    const int blocks = (N + BM - 1) / BM;
    attn_flash_kernel<DMAX, BM, BN, TRT, TCT, TRU, TCU, ONLINE, DSTATIC>
        <<<blocks, TPB, smem_b, st>>>(d_v, d_k, N, D, sroot, rinv, d_shift, d_energy);
    return 0;
}

// mode: 0 = SHIFT single pass, 1 = ONLINE softmax
#define LF_FLA(DMAX, BM, BN, TRT, TCT, TRU, TCU, ONL)                                     \
    do {                                                                                  \
        if (D == DMAX)                                                                    \
            return flash_launch_tpl<DMAX, BM, BN, TRT, TCT, TRU, TCU, ONL, DMAX>(         \
                g_ws.d_Q, g_ws.d_P, N, D, sroot, rinv, sh, d_energy, st);                 \
        return flash_launch_tpl<DMAX, BM, BN, TRT, TCT, TRU, TCU, ONL, 0>(                \
            g_ws.d_Q, g_ws.d_P, N, D, sroot, rinv, sh, d_energy, st);                     \
    } while (0)

static int flash_launch(int N, int D, int mode, double sroot, double rinv,
                        const double* d_shift, double* d_energy, cudaStream_t st) {
    const double* sh = (mode == 0) ? d_shift : nullptr;
    if (mode == 0) {
        if (D <= 16) LF_FLA(16, 32, 64, 8, 4, 2, 4, false);
        if (D <= 32) LF_FLA(32, 32, 64, 8, 4, 4, 4, false);
        LF_FLA(64, 32, 64, 4, 4, 4, 4, false);
    }
    if (D <= 16) LF_FLA(16, 32, 64, 8, 4, 2, 4, true);
    if (D <= 32) LF_FLA(32, 32, 64, 8, 4, 4, 4, true);
    LF_FLA(64, 32, 64, 4, 4, 4, 4, true);
    return -1;
}

// Enqueue FlashAttention prep pass (non-blocking): max_j ||P_j|| and per-row
// Cauchy-Schwarz shift, recording ev_oz_stats_done when h_fprep lands on host.
static int flash_prepare_enqueue(int N, int D, double sroot) {
    if (ensure_dev(g_ws.d_fshift, g_ws.d_fshift_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_fprep, g_ws.d_fprep_cap, static_cast<size_t>(1)) != 0) return -1;
    if (ensure_pinned(g_ws.h_fprep, g_ws.h_fprep_cap, static_cast<size_t>(1)) != 0) return -1;
    flash_prep_init_kernel<<<1, 1, 0, g_ws.stream_attn>>>(g_ws.d_fprep);
    const int nblk_k = std::min(256, std::max(1, (N + 7) / 8));
    flash_knorm_kernel<<<nblk_k, 256, 0, g_ws.stream_attn>>>(g_ws.d_P, N, D, g_ws.d_fprep);
    const int nblk_v = std::min(256, std::max(1, (N + 7) / 8));
    flash_rowshift_kernel<<<nblk_v, 256, 0, g_ws.stream_attn>>>(g_ws.d_Q, N, D, sroot, g_ws.d_fshift, g_ws.d_fprep);
    CUDA_CHECK(cudaMemcpyAsync(g_ws.h_fprep, g_ws.d_fprep, sizeof(FlashPrep),
                               cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_oz_stats_done, g_ws.stream_attn));
    return 0;
}

// Synchronize enqueued FlashAttention prep and decode status:
// Returns 0 (SHIFT usable), 1 (use ONLINE), 2 (not usable, fall back).
static int flash_prepare_finish() {
    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_oz_stats_done));
    const int fl = g_ws.h_fprep->flag;
    if (fl & 2) return 2;
    if (fl & 1) return 1;
    return 0;
}

static int flash_prepare(int N, int D, double sroot) {
    if (flash_prepare_enqueue(N, D, sroot) != 0) return -1;
    return flash_prepare_finish();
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

        int threads_sm = (N >= 4096) ? 512 : ((N <= 256) ? 128 : 256);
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

// Fast exact-FP64 fallback from Engine 1: prefers fused FP64 FlashAttention
// when D <= 64 and N >= flash_min_n (avoiding the ~9x slower Engine-2 cliff on
// overflow storms / extreme inputs), otherwise falls back to Engine 2.
static int run_fallback_after_engine1(int N, int D, int* used_engine) {
    if (D <= 64 && N >= g_ws.flash_min_n && g_ws.force_engine == 0) {
        const double one = 1.0;
        const double zero = 0.0;
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, N, D,
            &one,
            g_ws.d_M, D,
            g_ws.d_P, D,
            &zero,
            g_ws.d_Q, D));
        const double sroot = std::sqrt(static_cast<double>(D));
        const double rinv = 1.0 / sroot;
        const int pr = flash_prepare(N, D, sroot);
        if (pr < 0) return -1;
        if (pr != 2) {
            const int mode = (N >= g_ws.flash_shift_min_n && pr == 0) ? 0 : 1;
            if (flash_launch(N, D, mode, sroot, rinv,
                             (mode == 0) ? g_ws.d_fshift : nullptr,
                             g_ws.d_energy, g_ws.stream_attn) != 0) return -1;
            *used_engine = 3;
            return 0;
        }
        const double aq = 1.0 / sroot;
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, N, D,
            &aq,
            g_ws.d_M, D,
            g_ws.d_P, D,
            &zero,
            g_ws.d_Q, D));
    }
    *used_engine = 2;
    return run_engine2_fp64_after_q(N, D);
}

static int ensure_engine1_buffers(int N, int D) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    const int B_strip = compute_bstrip(N, D);

    if (ensure_dev(g_ws.d_Q3, g_ws.d_Q3_cap, static_cast<size_t>(N) * 3 * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_P3, g_ws.d_P3_cap, static_cast<size_t>(N_pad) * 3 * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_Ph_raw, g_ws.d_Ph_raw_cap, static_cast<size_t>(N_pad) * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_P_f32, g_ws.d_P_f32_cap, static_cast<size_t>(N_pad) * D_pad) != 0) return -1;
    if (D != D_pad) {
        if (ensure_dev(g_ws.d_P_raw_f32, g_ws.d_P_raw_f32_cap, static_cast<size_t>(N) * D) != 0) return -1;
    }

    const size_t strip_sn = static_cast<size_t>(B_strip) * N_pad;
    if (ensure_dev(g_ws.d_S, g_ws.d_S_cap, strip_sn) != 0) return -1;
    if (ensure_dev(g_ws.d_A_tail_h, g_ws.d_A_tail_h_cap, strip_sn) != 0) return -1;
    if (ensure_dev(g_ws.d_U_tail, g_ws.d_U_tail_cap, static_cast<size_t>(B_strip) * D_pad) != 0) return -1;
<<<<<<< HEAD
    if (ensure_dev(g_ws.d_tail_frac, g_ws.d_tail_frac_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_drop_bound, g_ws.d_drop_bound_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_row_max, g_ws.d_row_max_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_top_entries, g_ws.d_top_entries_cap, static_cast<size_t>(B_strip) * MAX_TOP_PER_ROW) != 0) return -1;
=======
    if (ensure_dev(g_ws.d_drop_bound, g_ws.d_drop_bound_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_row_max, g_ws.d_row_max_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_top_cols, g_ws.d_top_cols_cap, static_cast<size_t>(B_strip) * MAX_TOP_PER_ROW) != 0) return -1;
>>>>>>> 6d8ec9a (v13)
    if (ensure_dev(g_ws.d_top_cnt, g_ws.d_top_cnt_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_row_sum, g_ws.d_row_sum_cap, static_cast<size_t>(B_strip)) != 0) return -1;

    return 0;
}

// -----------------------------------------------------------------------------
// Streamed-P overlap (V9-E)
//
// P is the largest H2D payload of an attention solve and the link is narrow
// (~3-5 GB/s measured on slurm-cn01), so a single pageable cudaMemcpyAsync
// serialises several ms in front of every GPU phase.  Instead P is copied in B
// row chunks on a dedicated non-blocking stream, and the per-chunk Engine-1
// work (q_gemm for those rows, Ozaki prep, and the two disjoint halves of the
// score matrix) runs on stream_attn as soon as that chunk lands.
//
// Score-matrix coverage: for chunk b covering key rows [r0, r0+rb_pad) the two
// GEMMs fill
//   top-right   queries i < r0                (needs only Q of earlier chunks)
//   bottom strip queries i in [r0, r0+rb)     (all keys < r0+rb_pad)
// which is a disjoint partition of the whole N x N_pad matrix (each (i,j) pair
// is written exactly once, by the later of the two owning chunks).
// -----------------------------------------------------------------------------
static int g_pch_rows[MAX_P_CHUNKS];

// Front-loaded 5-chunk Expanding-L P schedule (aligned to 8 rows for Tensor Cores),
// falling back to 4 uniform chunks for smaller N.
static int plan_p_chunks(int N) {
    static const double f11[5] = {0.0625, 0.125, 0.1875, 0.25, 0.375};
    static const double f4u[4] = {0.25, 0.25, 0.25, 0.25};
    auto try_sched = [&](const double* frac, int k) -> int {
        for (int n = k; n >= 2; --n) {
            int acc = 0;
            int ok = 1;
            for (int i = 0; i + 1 < n; ++i) {
                int r = static_cast<int>(static_cast<double>(N) * frac[i]) & ~7;
                if (r < MIN_STREAM_P_CHUNK_ROWS) { ok = 0; break; }
                g_pch_rows[i] = r;
                acc += r;
            }
            if (!ok) continue;
            int last = N - acc;
            if (last < 8) continue;
            g_pch_rows[n - 1] = last;
            return n;
        }
        return 0;
    };
    int res = try_sched(f11, 5);
    return (res > 0) ? res : try_sched(f4u, 4);
}

static int ensure_pchunk_slots(size_t bytes_per_slot) {
    if (bytes_per_slot <= g_ws.h_pchunk_cap_bytes) return 0;
    CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_h2d));
    for (int i = 0; i < P_CHUNK_SLOTS; ++i) {
        if (g_ws.h_pchunk[i]) CUDA_CHECK(cudaFreeHost(g_ws.h_pchunk[i]));
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_pchunk[i], bytes_per_slot, cudaHostAllocDefault));
    }
    g_ws.h_pchunk_cap_bytes = bytes_per_slot;
    return 0;
}

// Returns 0 on success, 1 to abort streamed FP32 P and fall back to exact FP64, -1 on CUDA error.
static int issue_p_chunk(const double* P, int D, int b, const int* rows, bool p_f32) {
    int r0 = 0;
    for (int i = 0; i < b; ++i) r0 += rows[i];
    const size_t off = static_cast<size_t>(r0) * D;
    const size_t elems = static_cast<size_t>(rows[b]) * D;
    const int slot = b % P_CHUNK_SLOTS;
    if (b >= P_CHUNK_SLOTS) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_pchunk[b - P_CHUNK_SLOTS]));
    if (p_f32) {
        double cmax = 0.0;
        int cfin = 1;
        float* hdst = static_cast<float*>(g_ws.h_pchunk[slot]);
        host_f64_to_f32_scan(P + off, hdst, elems, &cmax, &cfin, true);
        if (!cfin || cmax > 16.0) return 1;
        const int D_pad = ((D + 7) / 8) * 8;
        float* d_dst = (D == D_pad) ? g_ws.d_P_f32 : g_ws.d_P_raw_f32;
        CUDA_CHECK(cudaMemcpyAsync(d_dst + off, hdst, elems * sizeof(float),
                                   cudaMemcpyHostToDevice, g_ws.stream_h2d));
    } else {
        const size_t nb = elems * sizeof(double);
        host_stream_copy(g_ws.h_pchunk[slot], P + off, nb, 1);
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P + off, g_ws.h_pchunk[slot], nb,
                                   cudaMemcpyHostToDevice, g_ws.stream_h2d));
    }
    CUDA_CHECK(cudaEventRecord(g_ws.ev_pchunk[b], g_ws.stream_h2d));
    return 0;
}

static int issue_p_chunks(const double* P, int N, int D, int nch, const int* rows,
                          const double* M, size_t m_bytes, const int64_t* coords, size_t c_bytes,
                          bool p_f32) {
    if (ensure_engine1_buffers(N, D) != 0) return -1;
    char* pmc_h = g_ws.h_pmc_stage;
    std::memcpy(pmc_h, M, m_bytes);
    std::memcpy(pmc_h + m_bytes, coords, c_bytes);
    CUDA_CHECK(cudaMemcpyAsync(g_ws.d_M, pmc_h, static_cast<size_t>(m_bytes),
                               cudaMemcpyHostToDevice, g_ws.stream_h2d));
    CUDA_CHECK(cudaMemcpyAsync(g_ws.d_coords, pmc_h + m_bytes, static_cast<size_t>(c_bytes),
                               cudaMemcpyHostToDevice, g_ws.stream_h2d));
    // Remaining chunks are issued from the compute loop (see
    // launch_engine1_streamed) so the GPU never idles while the host queues
    // copies; only chunk 0 is queued here.
    int maxrows = 0;
    for (int b = 0; b < nch; ++b) maxrows = std::max(maxrows, rows[b]);
    const size_t elem_sz = p_f32 ? sizeof(float) : sizeof(double);
    if (ensure_pchunk_slots(static_cast<size_t>(maxrows) * D * elem_sz) != 0) return -1;
    return issue_p_chunk(P, D, 0, rows, p_f32);
}

// Restore exact FP64 d_P and d_Q from host P before any exact-FP64 fallback or
// flagged-row recomputation when streamed FP32 P H2D was active.
static int restore_exact_fp64_pq(const double* P, int N, int D, bool* p_sent_f32) {
    if (!(*p_sent_f32)) return 0;
    const size_t p_bytes = static_cast<size_t>(N) * D * sizeof(double);
    CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, P, p_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
    const double alpha_q = 1.0 / std::sqrt(static_cast<double>(D));
    const double dzero = 0.0;
    CUBLAS_CHECK(cublasDgemm(
        g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        D, N, D,
        &alpha_q,
        g_ws.d_M, D,
        g_ws.d_P, D,
        &dzero,
        g_ws.d_Q, D));
    *p_sent_f32 = false;
    return 0;
}

// Per-chunk Engine-1 prologue: optional FP32->FP64 P unpack, exact FP64 q_gemm,
// single-pass FP16-K3 prep, and two disjoint K=3*D_pad score blocks straight
// into d_S.  Returns 0 on success, 1 to abort to exact FP64, -1 on CUDA error.
int launch_engine1_streamed(int N, int D, int nch, const int* rows, const double* P, bool p_f32) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    const int K3 = 3 * D_pad;
    const float one = 1.0f;
    const float zero = 0.0f;
    const double alpha_q = 1.0 / std::sqrt(static_cast<double>(D));
    const double dzero = 0.0;
    const bool p_f32_direct = p_f32 && (D == D_pad);
    const int write_p_f32 = p_f32_direct ? 0 : 1;

    if (ensure_engine1_buffers(N, D) != 0) return -1;

    init_k3_stats_kernel<<<1, 1, 0, g_ws.stream_attn>>>(g_ws.d_oz_stats);

    static const char* const PC_LBL[2 * MAX_P_CHUNKS] = {
        "c0w", "c0x", "c1w", "c1x", "c2w", "c2x", "c3w", "c3x",
        "c4w", "c4x", "c5w", "c5x", "c6w", "c6x", "c7w", "c7x"};

    int r0 = 0;
    int issued = 1;  // chunk 0 was queued by issue_p_chunks
    for (int b = 0; b < nch; ++b) {
        const int rb = rows[b];
        const int rb_pad = (b + 1 == nch) ? (N_pad - r0) : rb;
        const int nq_pad = r0 + rb_pad;
        prof_mark(PC_LBL[2 * b]);
        CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_attn, g_ws.ev_pchunk[b], 0));

        if (p_f32) {
            const size_t off = static_cast<size_t>(r0) * D;
            const size_t elems = static_cast<size_t>(rb) * D;
            const float* src_f32 = (D == D_pad ? g_ws.d_P_f32 : g_ws.d_P_raw_f32) + off;
            const int ublks = std::min(1024, std::max(1, static_cast<int>(((elems + 3) / 4 + 255) / 256)));
            unpack_p_f32_to_f64_kernel<<<ublks, 256, 0, g_ws.stream_attn>>>(
                src_f32, g_ws.d_P + off, elems);
        }

        // Q[:, r0:r0+rb] = M @ P[r0:r0+rb]^T / sqrt(D)  (Q is D x N, ld = D)
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, rb, D,
            &alpha_q,
            g_ws.d_M, D,
            g_ws.d_P + static_cast<size_t>(r0) * D, D,
            &dzero,
            g_ws.d_Q + static_cast<size_t>(r0) * D, D));

        // Single-pass FP16-K3 prep for Q rows [r0, r0+rb) and P rows [r0, r0+rb_pad)
        const int warps_per_blk = 8;
        const int prep_blks = (rb + rb_pad + warps_per_blk - 1) / warps_per_blk;
        prepare_fp16_k3_kernel<<<prep_blks, warps_per_blk * 32, 0, g_ws.stream_attn>>>(
            g_ws.d_Q, g_ws.d_P, N, N_pad, D, D_pad,
            g_ws.d_Q3, g_ws.d_P3, g_ws.d_Ph_raw, g_ws.d_P_f32, write_p_f32,
            g_ws.d_oz_stats, r0, rb, r0, rb_pad);

        // ONE K=3*D_pad HGEMM per disjoint block emits exact scores directly into d_S
        // (half the FLOPs and half the operand HBM traffic of K=6*D_pad Ozaki).
        if (r0 > 0) {
            CUBLAS_CHECK(cublasGemmEx(
                g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                rb_pad, r0, K3,
                &one,
                g_ws.d_P3 + static_cast<size_t>(r0) * K3, CUDA_R_16F, K3,
                g_ws.d_Q3, CUDA_R_16F, K3,
                &zero,
                g_ws.d_S + r0, CUDA_R_32F, N_pad,
                CUBLAS_COMPUTE_32F, score_gemm_algo(N)));
        }
        CUBLAS_CHECK(cublasGemmEx(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            nq_pad, rb, K3,
            &one,
            g_ws.d_P3, CUDA_R_16F, K3,
            g_ws.d_Q3 + static_cast<size_t>(r0) * K3, CUDA_R_16F, K3,
            &zero,
            g_ws.d_S + static_cast<size_t>(r0) * N_pad, CUDA_R_32F, N_pad,
            CUBLAS_COMPUTE_32F, score_gemm_algo(N)));
        prof_mark(PC_LBL[2 * b + 1]);

        // Launch chunk b compute FIRST so the GPU never stalls waiting on
        // chunk b+1's CPU staging copy (at most 2 copies in flight).
        while (issued <= b + 1 && issued < nch) {
            int irc = issue_p_chunk(P, D, issued, rows, p_f32);
            if (irc != 0) return irc;
            ++issued;
        }

        r0 += rb;
    }

    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_oz_stats, g_ws.d_oz_stats, sizeof(K3Stats),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_oz_stats_done, g_ws.stream_attn));
    prof_mark("prep");
    return 0;
}

int launch_engine1_prep(int N, int D) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    if (ensure_engine1_buffers(N, D) != 0) return -1;
    init_k3_stats_kernel<<<1, 1, 0, g_ws.stream_attn>>>(g_ws.d_oz_stats);
    const int warps_per_blk = 8;
    const int prep_blks = (N + N_pad + warps_per_blk - 1) / warps_per_blk;
    prepare_fp16_k3_kernel<<<prep_blks, warps_per_blk * 32, 0, g_ws.stream_attn>>>(
        g_ws.d_Q, g_ws.d_P, N, N_pad, D, D_pad,
        g_ws.d_Q3, g_ws.d_P3, g_ws.d_Ph_raw, g_ws.d_P_f32, 1,
        g_ws.d_oz_stats, 0, N, 0, N_pad);

    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_oz_stats, g_ws.d_oz_stats, sizeof(K3Stats),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_oz_stats_done, g_ws.stream_attn));
    prof_mark("prep");
    return 0;
}

__global__ void gather_flag_q_kernel(
    const double* __restrict__ Q,
    const int* __restrict__ flag_idx,
    int b0,
    int bc,
    int D,
    double* __restrict__ Qout) {
    if (((D & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(Q) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(Qout) & 15u) == 0)) {
        const int d2 = D >> 1;
        const int total2 = bc * d2;
        const double2* Q2 = reinterpret_cast<const double2*>(Q);
        double2* Qout2 = reinterpret_cast<double2*>(Qout);
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total2; idx += gridDim.x * blockDim.x) {
            const int i = idx / d2;
            const int d = idx - i * d2;
            const int row = flag_idx[b0 + i];
            Qout2[idx] = __ldg(Q2 + static_cast<size_t>(row) * d2 + d);
        }
        return;
    }
    const int total = bc * D;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int i = idx / D;
        const int d = idx - i * D;
        const int row = flag_idx[b0 + i];
        Qout[idx] = __ldg(Q + static_cast<size_t>(row) * D + d);
    }
}

template <int THREADS>
__global__ __launch_bounds__(THREADS)
void flag_softmax_kernel(
    double* __restrict__ S,
    int N,
    int bc,
    double* __restrict__ lsum_out) {
    const int i = blockIdx.x;
    if (i >= bc) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = THREADS >> 5;
    __shared__ double smem[32];
    double* row = S + static_cast<size_t>(i) * N;
    const bool d2_ok = ((N & 1) == 0) && ((reinterpret_cast<uintptr_t>(S) & 15u) == 0);
    const int n2 = N >> 1;

    double mx = -INFINITY;
    if (d2_ok) {
        const double2* row2 = reinterpret_cast<const double2*>(row);
        double mx0 = -INFINITY, mx1 = -INFINITY;
        #pragma unroll 2
        for (int j = tid; j < n2; j += THREADS) {
            const double2 v = row2[j];
            mx0 = fmax(mx0, v.x);
            mx1 = fmax(mx1, v.y);
        }
        mx = fmax(mx0, mx1);
    } else {
        for (int j = tid; j < N; j += THREADS) mx = fmax(mx, row[j]);
    }
    mx = warp_reduce_max(mx);
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? smem[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    const double rmax = smem[0];

    double sum = 0.0;
    if (d2_ok) {
        double2* row2 = reinterpret_cast<double2*>(row);
        #pragma unroll 2
        for (int j = tid; j < n2; j += THREADS) {
            const double2 v = row2[j];
            double2 w;
            w.x = exp(v.x - rmax);
            w.y = exp(v.y - rmax);
            row2[j] = w;
            sum += w.x + w.y;
        }
    } else {
        for (int j = tid; j < N; j += THREADS) {
            double w = exp(row[j] - rmax);
            row[j] = w;
            sum += w;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? smem[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) lsum_out[i] = v;
    }
}

static int launch_flag_softmax(int bc, int N) {
    if (N >= 4096) {
        flag_softmax_kernel<512><<<bc, 512, 0, g_ws.stream_attn>>>(
            g_ws.d_flag_S, N, bc, g_ws.d_flag_lsum);
    } else {
        flag_softmax_kernel<256><<<bc, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_flag_S, N, bc, g_ws.d_flag_lsum);
    }
    return 0;
}

__global__ void flag_energy_kernel(
    const double* __restrict__ U,
    const double* __restrict__ lsum,
    const int* __restrict__ flag_idx,
    int b0,
    int bc,
    int D,
    double* __restrict__ energy) {
    const int i = blockIdx.x;
    if (i >= bc) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    __shared__ double smem[32];
    const double inv = (lsum[i] > 0.0) ? (1.0 / lsum[i]) : 0.0;
    const double* u = U + static_cast<size_t>(i) * D;
    double e = 0.0;
    if (((D & 1) == 0) && ((reinterpret_cast<uintptr_t>(U) & 15u) == 0)) {
        const double2* u2 = reinterpret_cast<const double2*>(u);
        const int d2 = D >> 1;
        for (int d = tid; d < d2; d += blockDim.x) {
            const double2 v = __ldg(u2 + d);
            const double vx = v.x * inv;
            const double vy = v.y * inv;
            e = fma(vx, vx, e);
            e = fma(vy, vy, e);
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            double v = __ldg(u + d) * inv;
            e = fma(v, v, e);
        }
    }
    e = warp_reduce_sum(e);
    if (lane == 0) smem[wid] = e;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? smem[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) energy[flag_idx[b0 + i]] = v;
    }
}

int run_flag_recompute_cublas(const double* P, int N, int D, int* used_engine, bool* used_split_u,
                              bool* p_sent_f32, bool* out_zero_recomp) {
    *out_zero_recomp = false;
    if (!g_ws.recomp_pending) return 0;
    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_flag_cnt));
    g_ws.recomp_pending = false;
    int cnt = g_ws.h_attn_flags->flag_cnt;
    const int ovf = g_ws.h_attn_flags->top_ovf;
    if (cnt < 0) cnt = 0;
    if (cnt > N) cnt = N;
    if (g_ws.profile_attn) {
        std::fprintf(stderr, "[FLAGS] rows=%d flagged=%d top_ovf=%d maxE=%.3e nf=%d\n",
                     N, cnt, ovf, g_ws.h_attn_flags->max_energy, g_ws.h_attn_flags->energy_nonfinite);
    }
    // NaN/Inf overflow in softmax or >= 25% rows flagged (e.g. flat-score
    // storm): restore exact FP64 P/Q and fall back cleanly.
    if (ovf != 0 || (cnt >= N / 4 && N >= 256)) {
        *used_split_u = false;
        if (restore_exact_fp64_pq(P, N, D, p_sent_f32) != 0) return -1;
        return run_fallback_after_engine1(N, D, used_engine);
    }
    if (cnt <= 0) {
        *out_zero_recomp = true;
        return 0;
    }

    if (restore_exact_fp64_pq(P, N, D, p_sent_f32) != 0) return -1;

    const size_t max_buf_elems = static_cast<size_t>(16) * 1024 * 1024;
    int batch = static_cast<int>(std::min<long long>(cnt, std::max<long long>(1, max_buf_elems / std::max(N, 1))));
    if (batch < 1) batch = 1;
    if (ensure_dev(g_ws.d_flag_S, g_ws.d_flag_S_cap, static_cast<size_t>(batch) * N) != 0) return -1;
    if (ensure_dev(g_ws.d_flag_Q, g_ws.d_flag_Q_cap, static_cast<size_t>(batch) * D) != 0) return -1;
    if (ensure_dev(g_ws.d_flag_U, g_ws.d_flag_U_cap, static_cast<size_t>(batch) * D) != 0) return -1;
    if (ensure_dev(g_ws.d_flag_lsum, g_ws.d_flag_lsum_cap, static_cast<size_t>(batch)) != 0) return -1;
    const double one = 1.0;
    const double zero = 0.0;
    for (int b0 = 0; b0 < cnt; b0 += batch) {
        int bc = std::min(batch, cnt - b0);
        int gwork = ((D & 1) == 0) ? (bc * (D >> 1)) : (bc * D);
        int gblocks = std::min(1024, std::max(1, (gwork + 255) / 256));
        gather_flag_q_kernel<<<gblocks, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_Q, g_ws.d_flag_idx, b0, bc, D, g_ws.d_flag_Q);
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, bc, D,
            &one,
            g_ws.d_P, D,
            g_ws.d_flag_Q, D,
            &zero,
            g_ws.d_flag_S, N));
        launch_flag_softmax(bc, N);
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, bc, N,
            &one,
            g_ws.d_P, D,
            g_ws.d_flag_S, N,
            &zero,
            g_ws.d_flag_U, D));
        int e_threads = (D <= 64) ? 64 : ((D <= 128) ? 128 : 256);
        flag_energy_kernel<<<bc, e_threads, 0, g_ws.stream_attn>>>(
            g_ws.d_flag_U, g_ws.d_flag_lsum, g_ws.d_flag_idx, b0, bc, D, g_ws.d_energy);
    }
    return 0;
}

int enqueue_attn_tail(const double* P, int N, int D, size_t p_elems, int steps,
                      bool* used_split_u, int* used_engine, bool* p_sent_f32,
                      double oz_max_p, bool* out_stats_ready_on_host) {
    *out_stats_ready_on_host = false;
    bool zero_recomp = false;
    if (*used_split_u) {
        if (run_flag_recompute_cublas(P, N, D, used_engine, used_split_u, p_sent_f32, &zero_recomp) != 0) return -1;
        prof_mark("flag_recompute");
    } else {
        g_ws.recomp_pending = false;
    }
    if (steps > 0) {
        if (zero_recomp && (*used_engine == 1)) {
            // Fast path: K3Stats already verified all P finite and max_abs_p, and
            // sparse_u_top_f4_kernel already fused max_energy + finiteness into h_attn_flags.
            g_ws.h_stats->max_abs_p = oz_max_p;
            g_ws.h_stats->max_energy = g_ws.h_attn_flags->max_energy;
            g_ws.h_stats->all_finite = (g_ws.h_attn_flags->energy_nonfinite == 0) ? 1 : 0;
            g_ws.h_stats->pad = 0;
            *out_stats_ready_on_host = true;
        } else {
            init_attn_stats_kernel<<<1, 1, 0, g_ws.stream_attn>>>(g_ws.d_stats);
            int sblocks = std::min(128, std::max(1, static_cast<int>((p_elems + 255) / 256)));
            compute_attn_stats_kernel<<<sblocks, 256, 0, g_ws.stream_attn>>>(
                g_ws.d_P, p_elems, g_ws.d_energy, N, g_ws.d_stats);
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_stats, g_ws.d_stats, sizeof(AttnStats), cudaMemcpyDeviceToHost, g_ws.stream_attn));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stats_done, g_ws.stream_attn));
        }
    }
    CUDA_CHECK(cudaEventRecord(g_ws.ev_attn_done, g_ws.stream_attn));
    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_energy_stage, g_ws.d_energy, static_cast<size_t>(N) * sizeof(double),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    return 0;
}

int finish_engine1_after_prep(
    const double* P, int N, int D, int* used_engine, bool* used_split_u,
    bool* p_sent_f32, double* out_err_bound, double* out_max_abs_p,
    bool s_precomputed) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    const int B_strip = compute_bstrip(N, D);

    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_oz_stats_done));

    const K3Stats& st = *g_ws.h_oz_stats;
    const double trunc_S_bound =
        st.max_q_rem * st.max_p_norm +
        st.max_q_norm * st.max_p_rem +
        st.max_q1_norm * st.max_p1_norm +
        st.max_q0s_err * st.max_p1_norm +
        st.max_q1_norm * st.max_p0s_err +
        st.max_q_rem * st.max_p_rem;
    const double eps_fp32_half = 0.5 * 1.1920928955078125e-7;
    const double f32ulp_S_bound = eps_fp32_half * st.max_q_norm * st.max_p_norm;
    const double err_S_bound = trunc_S_bound + f32ulp_S_bound;
    const double mqmp = st.max_q_norm * st.max_p_norm;
    *out_err_bound = err_S_bound;
    *out_max_abs_p = st.max_abs_p;
    *used_split_u = false;
    if (g_ws.profile_attn) {
        std::fprintf(stderr, "[STATS] N=%d D=%d K3 err=%.3e trunc=%.3e f32ulp=%.3e mq=%.2f mp=%.2f mqmp=%.1f maxq=%.2f maxp=%.2f\n",
            N, D, err_S_bound, trunc_S_bound, f32ulp_S_bound,
            st.max_q_norm, st.max_p_norm, mqmp, st.max_abs_q, st.max_abs_p);
    }

    const bool ok = st.all_finite &&
                    (st.max_abs_p <= 16.0) &&
                    (st.max_abs_q <= 16.0) &&
                    (st.max_q_norm > 0.0) &&
                    (trunc_S_bound <= 1.0e-4) &&
                    (mqmp <= 600.0);
    if (!ok) {
        if (restore_exact_fp64_pq(P, N, D, p_sent_f32) != 0) return -1;
        return run_fallback_after_engine1(N, D, used_engine);
    }

    *used_engine = 1;
    *used_split_u = true;
    const float one = 1.0f;
    const float zero = 0.0f;
    const int K3 = 3 * D_pad;
    const double tail_scale = std::exp(-static_cast<double>(SPLIT_U_THR));
    const double score_fac = std::expm1(std::max(0.0, err_S_bound));
    if (ensure_dev(g_ws.d_flag_idx, g_ws.d_flag_idx_cap, static_cast<size_t>(N)) != 0) return -1;
    CUDA_CHECK(cudaMemsetAsync(g_ws.d_attn_flags, 0, sizeof(AttnFlagsOut), g_ws.stream_attn));

    for (int row0 = 0; row0 < N; row0 += B_strip) {
        int bs = std::min(B_strip, N - row0);
        const half* Qr = g_ws.d_Q3 + static_cast<size_t>(row0) * K3;

        if (!s_precomputed) {
            CUBLAS_CHECK(cublasGemmEx(
                g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N_pad, bs, K3,
                &one,
                g_ws.d_P3, CUDA_R_16F, K3,
                Qr, CUDA_R_16F, K3,
                &zero,
                g_ws.d_S, CUDA_R_32F, N_pad,
                CUBLAS_COMPUTE_32F, score_gemm_algo(N)));
            prof_mark("S_gemm");
        }

        if (launch_engine1_onepass_softmax(bs, N, N_pad) != 0) {
            return -1;
        }
        prof_mark("split_softmax");

        // Single FP16 Tensor Core GEMM for U_tail = Ph_raw @ A_tail_h.
        CUBLAS_CHECK(cublasGemmEx(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D_pad, bs, N_pad,
            &one,
            g_ws.d_Ph_raw, CUDA_R_16F, D_pad,
            g_ws.d_A_tail_h, CUDA_R_16F, N_pad,
            &zero,
            g_ws.d_U_tail, CUDA_R_32F, D_pad,
            CUBLAS_COMPUTE_32F, utail_gemm_algo()));
        prof_mark("U_tail_gemm");

        const int sblocks = (bs + 7) / 8;
        if (D_pad <= 64) {
            sparse_u_top_f4_kernel<0><<<sblocks, 256, 0, g_ws.stream_attn>>>(
<<<<<<< HEAD
                g_ws.d_P_f32, g_ws.d_U_tail, g_ws.d_top_entries, g_ws.d_top_cnt,
                g_ws.d_row_sum, g_ws.d_tail_frac, g_ws.d_drop_bound, g_ws.d_row_max,
=======
                g_ws.d_Q, g_ws.d_P_f32, g_ws.d_U_tail, g_ws.d_top_cols, g_ws.d_top_cnt,
                g_ws.d_row_sum, g_ws.d_drop_bound, g_ws.d_row_max,
>>>>>>> 6d8ec9a (v13)
                tail_scale, score_fac, st.max_p_norm,
                g_ws.d_energy + row0, g_ws.d_flag_idx, g_ws.d_attn_flags,
                row0, N, bs, D, D_pad);
        } else if (D_pad <= 128) {
            sparse_u_top_f4_kernel<1><<<sblocks, 256, 0, g_ws.stream_attn>>>(
<<<<<<< HEAD
                g_ws.d_P_f32, g_ws.d_U_tail, g_ws.d_top_entries, g_ws.d_top_cnt,
                g_ws.d_row_sum, g_ws.d_tail_frac, g_ws.d_drop_bound, g_ws.d_row_max,
=======
                g_ws.d_Q, g_ws.d_P_f32, g_ws.d_U_tail, g_ws.d_top_cols, g_ws.d_top_cnt,
                g_ws.d_row_sum, g_ws.d_drop_bound, g_ws.d_row_max,
>>>>>>> 6d8ec9a (v13)
                tail_scale, score_fac, st.max_p_norm,
                g_ws.d_energy + row0, g_ws.d_flag_idx, g_ws.d_attn_flags,
                row0, N, bs, D, D_pad);
        } else {
            sparse_u_top_f4_kernel<2><<<sblocks, 256, 0, g_ws.stream_attn>>>(
<<<<<<< HEAD
                g_ws.d_P_f32, g_ws.d_U_tail, g_ws.d_top_entries, g_ws.d_top_cnt,
                g_ws.d_row_sum, g_ws.d_tail_frac, g_ws.d_drop_bound, g_ws.d_row_max,
=======
                g_ws.d_Q, g_ws.d_P_f32, g_ws.d_U_tail, g_ws.d_top_cols, g_ws.d_top_cnt,
                g_ws.d_row_sum, g_ws.d_drop_bound, g_ws.d_row_max,
>>>>>>> 6d8ec9a (v13)
                tail_scale, score_fac, st.max_p_norm,
                g_ws.d_energy + row0, g_ws.d_flag_idx, g_ws.d_attn_flags,
                row0, N, bs, D, D_pad);
        }
        prof_mark("sparse_top");
    }

    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_attn_flags, g_ws.d_attn_flags, sizeof(AttnFlagsOut),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_flag_cnt, g_ws.stream_attn));
    g_ws.recomp_pending = true;
    prof_mark("flags_copy");
    return 0;
}


static void d2h_worker_loop() {
    while (true) {
        D2HRingJob job;
        uint64_t cur_tail = 0;
        {
            std::unique_lock<std::mutex> lk(g_ws.d2h_mtx);
            g_ws.d2h_cv_work.wait(lk, []() {
                return g_ws.d2h_stop.load(std::memory_order_relaxed) ||
                       g_ws.d2h_head.load(std::memory_order_acquire) !=
                           g_ws.d2h_tail.load(std::memory_order_relaxed);
            });
            cur_tail = g_ws.d2h_tail.load(std::memory_order_relaxed);
            if (g_ws.d2h_head.load(std::memory_order_acquire) == cur_tail) {
                if (g_ws.d2h_stop.load(std::memory_order_relaxed)) return;
                continue;
            }
            job = g_ws.d2h_jobs[cur_tail % D2H_RING_SLOTS];
        }
        cudaError_t ce = cudaEventSynchronize(job.ev_ready);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "D2H worker cudaEventSynchronize error: %s\n",
                         cudaGetErrorString(ce));
            g_ws.d2h_err.store(true, std::memory_order_release);
        } else if (!g_ws.d2h_abort.load(std::memory_order_acquire)) {
            host_c20_to_f64(
                static_cast<const uint8_t*>(g_ws.h_grid_stage_out[job.slot]),
                g_ws.d2h_out_grid + job.out_off,
                job.n_elems,
                g_ws.d2h_nt_store);
        }
        {
            std::lock_guard<std::mutex> lk(g_ws.d2h_mtx);
            g_ws.d2h_tail.store(cur_tail + 1, std::memory_order_release);
            g_ws.d2h_cv_done.notify_all();
        }
    }
}

static void d2h_worker_stop_atexit() {
    if (!g_ws.d2h_worker_started) return;
    {
        std::lock_guard<std::mutex> lk(g_ws.d2h_mtx);
        g_ws.d2h_stop.store(true, std::memory_order_release);
    }
    g_ws.d2h_cv_work.notify_all();
    if (g_ws.d2h_worker.joinable()) g_ws.d2h_worker.join();
    g_ws.d2h_worker_started = false;
}

static void ensure_d2h_worker() {
    if (g_ws.d2h_worker_started) return;
    g_ws.d2h_stop.store(false, std::memory_order_relaxed);
    g_ws.d2h_head.store(0, std::memory_order_relaxed);
    g_ws.d2h_tail.store(0, std::memory_order_relaxed);
    g_ws.d2h_abort.store(false, std::memory_order_relaxed);
    g_ws.d2h_err.store(false, std::memory_order_relaxed);
    g_ws.d2h_worker = std::thread(d2h_worker_loop);
    g_ws.d2h_worker_started = true;
    std::atexit(d2h_worker_stop_atexit);
}

static void d2h_wait_slot(uint64_t seq) {
    if (seq < static_cast<uint64_t>(D2H_RING_SLOTS)) return;
    const uint64_t need_tail = seq - static_cast<uint64_t>(D2H_RING_SLOTS) + 1;
    if (g_ws.d2h_tail.load(std::memory_order_acquire) >= need_tail) return;
    std::unique_lock<std::mutex> lk(g_ws.d2h_mtx);
    g_ws.d2h_cv_done.wait(lk, [need_tail]() {
        return g_ws.d2h_tail.load(std::memory_order_acquire) >= need_tail;
    });
}

static void d2h_push_job(const D2HRingJob& job, uint64_t seq) {
    {
        std::lock_guard<std::mutex> lk(g_ws.d2h_mtx);
        g_ws.d2h_jobs[seq % D2H_RING_SLOTS] = job;
        g_ws.d2h_head.store(seq + 1, std::memory_order_release);
    }
    g_ws.d2h_cv_work.notify_one();
}

static void d2h_wait_all(uint64_t target_head) {
    if (g_ws.d2h_tail.load(std::memory_order_acquire) >= target_head) return;
    std::unique_lock<std::mutex> lk(g_ws.d2h_mtx);
    g_ws.d2h_cv_done.wait(lk, [target_head]() {
        return g_ws.d2h_tail.load(std::memory_order_acquire) >= target_head;
    });
}

}  // namespace

extern "C" int lf_init() {
    if (g_ws.initialized) return 0;

    if (const char* prof = std::getenv("LF_PROFILE")) {
        if (std::atoi(prof) > 0) g_ws.profile = 1;
    }
    if (const char* profa = std::getenv("LF_PROFILE_ATTN")) {
        if (std::atoi(profa) > 0) {
            g_ws.profile_attn = 1;
            for (int i = 0; i < 128; ++i) cudaEventCreate(&g_ws.prof_ev[i]);
        }
    }
    if (const char* feng = std::getenv("LF_FORCE_ENGINE")) g_ws.force_engine = std::atoi(feng);
    if (const char* fmd = std::getenv("LF_FLASH_MAX_D")) g_ws.flash_max_d = std::atoi(fmd);
    if (const char* fmin = std::getenv("LF_FLASH_MIN_N")) g_ws.flash_min_n = std::atoi(fmin);
    if (const char* fshn = std::getenv("LF_FLASH_SHIFT_MIN_N")) g_ws.flash_shift_min_n = std::atoi(fshn);
    if (const char* pf32 = std::getenv("LF_P_F32")) g_ws.use_p_f32 = std::atoi(pf32) ? 1 : 0;
    if (const char* sal = std::getenv("LF_SCORE_ALGO")) g_ws.score_algo_override = std::atoi(sal);
    if (const char* ual = std::getenv("LF_UTAIL_ALGO")) g_ws.utail_algo_override = std::atoi(ual);
    if (const char* occ2 = std::getenv("LF_OPS_OCC2")) g_ws.ops_occ2 = std::atoi(occ2) ? 1 : 0;

    mallopt(M_MMAP_THRESHOLD, 128 * 1024 * 1024);
    mallopt(M_TRIM_THRESHOLD, 128 * 1024 * 1024);

    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_attn, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_aux, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_grid, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_h2d, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_d2h, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_attn_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_stats_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_oz_stats_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_ovf_cnt, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_flag_cnt, cudaEventDisableTiming));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_attn_flags, sizeof(AttnFlagsOut), cudaHostAllocDefault));
    std::memset(g_ws.h_attn_flags, 0, sizeof(AttnFlagsOut));
    for (int i = 0; i < MAX_P_CHUNKS; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_pchunk[i], cudaEventDisableTiming));
    }
    for (int i = 0; i < STAGE_SLOTS; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_stage_h2d[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_stage_d2h[i], cudaEventDisableTiming));
    }
    for (int i = 0; i < D2H_RING_SLOTS; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_d2h_ring[i], cudaEventDisableTiming));
    }
    for (int i = 0; i < MAX_SKEW_PANELS; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_panel_done[i], cudaEventDisableTiming));
    }
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_panel_h2d[i], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_pm_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_r0_done, cudaEventDisableTiming));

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
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_range_kernel<32, 112, 8, 4>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_range_kernel<32, 116, 6, 4>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_range_kernel<32, 120, 4, 4>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_range_kernel<32, 124, 2, 4>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_range_kernel<32, 126, 1, 4>));

    g_ws.h_grid_stage_bytes = CHUNK_ELEMS * sizeof(double);

    for (int i = 0; i < D2H_RING_SLOTS; ++i) {
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_grid_stage_out[i], g_ws.h_grid_stage_bytes, cudaHostAllocDefault));
    }
    for (int i = 0; i < STAGE_SLOTS; ++i) {
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_grid_stage[i], g_ws.h_grid_stage_bytes, cudaHostAllocDefault));
    }
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_stats, sizeof(AttnStats), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_oz_stats, sizeof(K3Stats), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_ovf_count, sizeof(uint32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&g_ws.d_stats, sizeof(AttnStats)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_oz_stats, sizeof(K3Stats)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_attn_flags, sizeof(AttnFlagsOut)));
    CUDA_CHECK(cudaMemset(g_ws.d_attn_flags, 0, sizeof(AttnFlagsOut)));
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
    if (g_ws.profile_attn) { g_ws.prof_n = 0; prof_mark("start"); }

    double hms_solve0 = 0.0, hms_h2d_end = 0.0, hms_stats = 0.0;
    cudaEvent_t ev_g0 = nullptr, ev_g1 = nullptr, ev_g2 = nullptr;
    if (g_ws.profile) hms_solve0 = host_now_ms();
    cudaEvent_t ev_t0 = nullptr, ev_t1 = nullptr, ev_t2 = nullptr, ev_t3 = nullptr, ev_t4 = nullptr;
    struct ProfEventGuard {
        cudaEvent_t* evs[8];
        ~ProfEventGuard() {
            for (int i = 0; i < 8; ++i) {
                if (*evs[i]) {
                    cudaEventDestroy(*evs[i]);
                    *evs[i] = nullptr;
                }
            }
        }
    } prof_ev_guard{{&ev_g0, &ev_g1, &ev_g2, &ev_t0, &ev_t1, &ev_t2, &ev_t3, &ev_t4}};
    if (g_ws.profile) {
        cudaEventCreate(&ev_g0);
        cudaEventCreate(&ev_g1);
        cudaEventCreate(&ev_g2);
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
    const bool flash_cand = (D <= g_ws.flash_max_d) && (N >= g_ws.flash_min_n) && (g_ws.force_engine == 0);
    bool try_engine1 =
        (!flash_cand) &&
        (D <= 256) &&
        (g_ws.force_engine != 2) &&
        ((g_ws.force_engine == 1) || (N >= 2048 && static_cast<int64_t>(N) * N * D > 150000000LL));
    int pch_n = 0;
    bool stream_p = false;

    if (ensure_pinned(g_ws.h_pmc_stage, g_ws.h_pmc_cap, p_bytes + m_bytes + c_bytes) != 0) return -1;
    if (ensure_pinned(g_ws.h_energy_stage, g_ws.h_energy_cap, static_cast<size_t>(N)) != 0) return -1;

    // 1. Copy P, M, coords H2D (streamed row chunks overlap Engine-1 score GEMMs).
    bool p_sent_f32 = false;
    if (try_engine1 && p_elems >= MIN_STREAM_P_ELEMS && compute_bstrip(N, D) == N) {
        pch_n = plan_p_chunks(N);
        stream_p = (pch_n >= 2);
    }

    const double sroot_d = std::sqrt(static_cast<double>(D));
    const double rinv_d = 1.0 / sroot_d;
    // Fused FP64 FlashAttention applies 1/sqrt(D) per dot product (correctly
    // rounded) instead of scaling Q beforehand, so Q must stay unscaled when
    // the fused path is used.  Q = M P^T (D x N, column major), row i of Q is
    // the raw query vector V_i = M P_i, and T[i,j] = V_i . P_j exactly.
    const double alpha_q = flash_cand ? 1.0 : (1.0 / sroot_d);
    const double zero = 0.0;

    if (stream_p) {
        const bool want_p_f32 = (g_ws.use_p_f32 != 0);
        int irc = issue_p_chunks(P, N, D, pch_n, g_pch_rows, M, m_bytes, coords, c_bytes, want_p_f32);
        if (irc < 0) return -1;
        if (irc == 0) {
            p_sent_f32 = want_p_f32;
            prof_mark("h2d");
            if (g_ws.profile) cudaEventRecord(ev_t1, g_ws.stream_attn);
            irc = launch_engine1_streamed(N, D, pch_n, g_pch_rows, P, want_p_f32);
            if (irc < 0) return -1;
        }
        if (irc > 0) {
            // Non-finite or |P| > 16 encountered during streamed FP32 P scan:
            // abort streamed path cleanly and restore exact FP64 P on GPU.
            CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_h2d));
            CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
            stream_p = false;
            p_sent_f32 = false;
            try_engine1 = false;
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, P, p_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
            prof_mark("h2d");
            if (g_ws.profile) cudaEventRecord(ev_t1, g_ws.stream_attn);
        }
    } else {
        char* pmc_h = g_ws.h_pmc_stage;
        if (p_bytes <= static_cast<size_t>(4) * 1024 * 1024) {
            std::memcpy(pmc_h, P, p_bytes);
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, pmc_h, p_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, P, p_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        }
        std::memcpy(pmc_h + p_bytes, M, m_bytes);
        std::memcpy(pmc_h + p_bytes + m_bytes, coords, c_bytes);
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_M, pmc_h + p_bytes, m_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_coords, pmc_h + p_bytes + m_bytes, c_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        prof_mark("h2d");
        if (g_ws.profile) cudaEventRecord(ev_t1, g_ws.stream_attn);
    }

    if (!stream_p) {
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, N, D,
            &alpha_q,
            g_ws.d_M, D,
            g_ws.d_P, D,
            &zero,
            g_ws.d_Q, D));
    }

    prof_mark("q_gemm");

    bool used_flash = false;
    bool flash_prep_pending = false;
    if (flash_cand) {
        // Always screen finiteness (even if LF_FLASH_MIN_N < flash_shift_min_n)
        // so NaN is never silently dropped by fmax in ONLINE mode.
        // Enqueue asynchronously so small/medium grid H2D can overlap P H2D + prep.
        if (flash_prepare_enqueue(N, D, sroot_d) != 0) return -1;
        flash_prep_pending = true;
    }

    auto finish_flash_cand = [&]() -> int {
        if (!flash_prep_pending) return 0;
        flash_prep_pending = false;
        const int pr = flash_prepare_finish();
        if (pr < 0) return -1;
        int mode = -1;
        if (pr != 2) {
            mode = (N >= g_ws.flash_shift_min_n && pr == 0) ? 0 : 1;
        }
        if (mode >= 0) {
            if (flash_launch(N, D, mode, sroot_d, rinv_d,
                             (mode == 0) ? g_ws.d_fshift : nullptr,
                             g_ws.d_energy, g_ws.stream_attn) != 0) return -1;
            used_flash = true;
            prof_mark("flash_attn");
        } else {
            // Non-finite input or overflowed Cauchy-Schwarz bound: restore
            // pre-scaled Q and go straight to exact FP64 Engine 2.
            const double aq = 1.0 / sroot_d;
            CUBLAS_CHECK(cublasDgemm(
                g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                D, N, D,
                &aq,
                g_ws.d_M, D,
                g_ws.d_P, D,
                &zero,
                g_ws.d_Q, D));
            try_engine1 = false;
        }
        return 0;
    };

    int used_engine = 2;
    bool used_split_u = false;
    bool s_precomputed = stream_p;
    double err_S_bound = 0.0;
    double oz_max_p = 0.0;
    bool stats_ready_on_host = false;
    auto run_engine1_prep = [&]() -> int {
        if (stream_p) return 0;
        return launch_engine1_prep(N, D);
    };

    if (steps == 0) {
        if (flash_prep_pending && finish_flash_cand() != 0) return -1;
        if (used_flash) {
            used_engine = 3;
        } else if (try_engine1) {
            if (run_engine1_prep() != 0) return -1;
            if (finish_engine1_after_prep(P, N, D, &used_engine, &used_split_u, &p_sent_f32, &err_S_bound, &oz_max_p, s_precomputed) != 0) return -1;
        } else {
            if (run_engine2_fp64_after_q(N, D) != 0) return -1;
        }
        if (enqueue_attn_tail(P, N, D, p_elems, 0, &used_split_u, &used_engine, &p_sent_f32, oz_max_p, &stats_ready_on_host) != 0) return -1;
        if (g_ws.profile) cudaEventRecord(ev_t2, g_ws.stream_attn);
        host_memcpy_omp(out_grid, grid, g_elems * sizeof(double));
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
        std::memcpy(out_energy, g_ws.h_energy_stage, static_cast<size_t>(N) * sizeof(double));
        host_scatter_add_cpu(out_grid, out_energy, coords, N, W);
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

    const bool try_fp32 = (steps <= 4000) && (dt >= 0.0) && (dt <= 0.25) && std::isfinite(dt);
    size_t min_grid_bytes = g_elems * (try_fp32 ? sizeof(float) : sizeof(double));
    if (min_grid_bytes > g_ws.d_grid_bytes_cap) {
        size_t new_cap = std::max(min_grid_bytes, g_ws.d_grid_bytes_cap * 2);
        if (g_ws.d_grid0) CUDA_CHECK(cudaFree(g_ws.d_grid0));
        if (g_ws.d_grid1) CUDA_CHECK(cudaFree(g_ws.d_grid1));
        CUDA_CHECK(cudaMalloc(&g_ws.d_grid0, new_cap));
        CUDA_CHECK(cudaMalloc(&g_ws.d_grid1, new_cap));
        g_ws.d_grid_bytes_cap = new_cap;
    }

    const bool use_int24_h2d = try_fp32 && (g_elems >= MIN_INT24_GRID_ELEMS);
    if (use_int24_h2d) {
        size_t c20_bytes = ((g_elems + lf20::GROUP - 1) / lf20::GROUP) * lf20::BYTES_PER_GROUP + 16;
        size_t h2d_bytes = std::max(c20_bytes, g_elems * 3 + 16);
        if (ensure_dev(g_ws.d_grid_i24, g_ws.d_grid_i24_bytes_cap, h2d_bytes) != 0) return -1;
        if (ensure_dev(g_ws.d_grid_i24_out, g_ws.d_grid_i24_out_cap, h2d_bytes) != 0) return -1;
        if (ensure_ovf(std::max<size_t>(4096, g_elems / 64)) != 0) return -1;
    }

    size_t chunk_elems = choose_chunk_elems(g_elems);
    size_t d2h_chunk_elems = choose_d2h_chunk_elems(g_elems);
    size_t nchunks = (g_elems + chunk_elems - 1) / chunk_elems;
    size_t d2h_nchunks = (g_elems + d2h_chunk_elems - 1) / d2h_chunk_elems;
    bool h2d_done = false;
    bool use_fp64_grid = !try_fp32;
    bool i24_ok = true;
    const bool nt_store_output = g_elems >= NT_STORE_MIN_OUTPUT_ELEMS;

    // Unified zero-redundancy multi-panel time-skewed stencil pipeline.
    // LF_BAND_MODE=full forces the non-skewed full-grid trajectory.
    constexpr int SKEW_KMAX = 8;
    const char* band_mode_env = std::getenv("LF_BAND_MODE");
    const bool force_full = band_mode_env && (!std::strcmp(band_mode_env, "full") || !std::strcmp(band_mode_env, "legacy"));
    const bool force_skew = band_mode_env && !std::strcmp(band_mode_env, "skew");
    const bool skew_size_ok = force_skew ||
                              (g_elems >= 2000000 && steps >= 32) ||
                              (g_elems >= 1000000 && steps >= 32 && N <= 2048);
    int skew_h0 = 0;
    int skew_p_mid = 0;
    int skew_pr[MAX_SKEW_PANELS + 1] = {};
    const bool skew_high_ratio = (static_cast<int64_t>(H) >= static_cast<int64_t>(13) * steps);
    int skew_mt = 0;
    bool skew_eligible = false;
    if (!force_full && skew_size_ok && use_int24_h2d && (steps > 0) && (H >= 128) && ((W & 7) == 0) &&
        (static_cast<int64_t>(2) * steps + 2 * SKEW_KMAX <= H)) {
        const int h0 = ((2 * steps + 2 * SKEW_KMAX + 31) / 32) * 32;
        const int rem_h = H - h0;
        if (rem_h >= 2 * SKEW_KMAX) {
            skew_mt = skew_high_ratio ? 1 : 0;
            if (const char* mt = std::getenv("LF_SKEW_MT")) skew_mt = std::atoi(mt) ? 1 : 0;
            chunk_elems = skew_high_ratio ? ((g_elems > 4500000) ? 131072 : 65536) : 131072;
            d2h_chunk_elems = chunk_elems;
            nchunks = (g_elems + chunk_elems - 1) / chunk_elems;
            d2h_nchunks = (g_elems + d2h_chunk_elems - 1) / d2h_chunk_elems;
            int req_p = skew_high_ratio ? 8 : 2;
            if (const char* ep = std::getenv("LF_SKEW_P")) {
                int pv = std::atoi(ep);
                if (pv >= 1 && pv <= MAX_SKEW_PANELS - 1) req_p = pv;
            }
            req_p = std::min(req_p, std::min(std::max(1, rem_h / 32), MAX_SKEW_PANELS - 1));
            skew_pr[0] = 0;
            skew_pr[1] = h0;
            int prev = h0;
            int p_cnt = 0;
            for (int p = 1; p < req_p; ++p) {
                int target = ((h0 + static_cast<int>((static_cast<int64_t>(rem_h) * p) / req_p)) / 32) * 32;
                if (target < prev + 2 * SKEW_KMAX) target = ((prev + 2 * SKEW_KMAX + 31) / 32) * 32;
                if (H - target < 2 * SKEW_KMAX) break;
                skew_pr[p_cnt + 2] = target;
                prev = target;
                ++p_cnt;
            }
            skew_pr[p_cnt + 2] = H;
            skew_p_mid = p_cnt + 1;
            skew_h0 = h0;
            skew_eligible = (skew_p_mid >= 1);
        }
    }
    bool skew_pending = false;
    bool skew_done = false;
    float* skew_fin = nullptr;
    size_t h2d_slot_seq = 0;

    bool engine1_finish_pending = false;
    auto poll_engine1_finish = [&](bool wait_now) -> int {
        if (!engine1_finish_pending) return 0;
        if (!wait_now) {
            cudaError_t q = cudaEventQuery(g_ws.ev_oz_stats_done);
            if (q == cudaErrorNotReady) return 0;
            if (q != cudaSuccess) return -1;
        }
        engine1_finish_pending = false;
        return finish_engine1_after_prep(
            P, N, D, &used_engine, &used_split_u, &p_sent_f32,
            &err_S_bound, &oz_max_p, s_precomputed);
    };

    bool grid_waited_pchunk = false;
    auto wait_pchunk_on_grid = [&]() -> int {
        if (stream_p && pch_n > 0 && !grid_waited_pchunk) {
            grid_waited_pchunk = true;
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_grid, g_ws.ev_pchunk[pch_n - 1], 0));
        }
        return 0;
    };

    // Time-skewed panel H2D: convert + unpack rows [first_row, first_row+nrows)
    // straight into d_grid0 at element offset dst_off.  Exactly the same
    // int24 round-trip as the full-grid path, so the unpacked FP32 grid is
    // identical to what the banded code would see.
    auto skew_h2d_rows = [&](int first_row, int nrows, size_t dst_off) -> int {
        if (nrows <= 0) return 0;
        if (wait_pchunk_on_grid() != 0) return -1;
        const size_t elems = static_cast<size_t>(nrows) * static_cast<size_t>(W);
        const double* src = grid + static_cast<size_t>(first_row) * static_cast<size_t>(W);
        for (size_t soff = 0; soff < elems;) {
            const size_t len = std::min(chunk_elems, elems - soff);
            const size_t seq = h2d_slot_seq++;
            const int slot = static_cast<int>(seq % STAGE_SLOTS);
            if (seq >= static_cast<size_t>(STAGE_SLOTS)) {
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_h2d[slot]));
            }
            double cmax = 0.0;
            int cfin = 1;
            host_f64_to_int24_scan(src + soff, static_cast<uint8_t*>(g_ws.h_grid_stage[slot]),
                                   len, &cmax, &cfin);
            if (!cfin) {
                use_fp64_grid = true;
                i24_ok = false;
                return 1;
            }
            if (cmax > 2.0) {
                i24_ok = false;
                if (cmax > 4.0) use_fp64_grid = true;
                return 1;
            }
            const size_t off = dst_off + soff;
            CUDA_CHECK(cudaMemcpyAsync(
                g_ws.d_grid_i24 + off * 3,
                g_ws.h_grid_stage[slot],
                len * 3,
                cudaMemcpyHostToDevice,
                g_ws.stream_grid));
            launch_unpack_int24_to_f32(
                g_ws.d_grid_i24 + off * 3,
                static_cast<float*>(g_ws.d_grid0) + off,
                len,
                g_ws.stream_grid);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.stream_grid));
            if (poll_engine1_finish(false) != 0) return -1;
            soff += len;
        }
        return 0;
    };

    auto full_fp32_h2d = [&]() -> int {
        if (h2d_slot_seq > 0 || use_int24_h2d) {
            CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_grid));
        }
        if (wait_pchunk_on_grid() != 0) return -1;
        bool f32_ok = true;
        for (size_t c = 0; c < nchunks; ++c) {
            size_t off = c * chunk_elems;
            size_t len = std::min(chunk_elems, g_elems - off);
            int slot = static_cast<int>(c % STAGE_SLOTS);
            if (c >= static_cast<size_t>(STAGE_SLOTS)) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_h2d[slot]));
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
            if (poll_engine1_finish(false) != 0) return -1;
        }
        if (f32_ok) h2d_done = true;
        return 0;
    };

    auto full_fp64_h2d = [&]() -> int {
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
            size_t off = c * chunk_elems;
            size_t len = std::min(chunk_elems, g_elems - off);
            int slot = static_cast<int>(c % STAGE_SLOTS);
            if (c >= static_cast<size_t>(STAGE_SLOTS)) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_h2d[slot]));
            host_memcpy_omp(g_ws.h_grid_stage[slot], grid + off, len * sizeof(double));
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<double*>(g_ws.d_grid0) + off,
                g_ws.h_grid_stage[slot],
                len * sizeof(double),
                cudaMemcpyHostToDevice,
                g_ws.stream_grid));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.stream_grid));
        }
        return 0;
    };

    // For large grids (> 2.5M elems) or small P (< 2 MiB), launch FlashAttention
    // before grid H2D so the GPU never waits on host encode; for large-P hotspot
    // shapes, overlap panel-0 int24 H2D with P H2D + flash_prepare first.
    if (flash_prep_pending && (g_elems > 2500000 || p_bytes < static_cast<size_t>(2) * 1024 * 1024)) {
        if (finish_flash_cand() != 0) return -1;
    }
    if (!flash_prep_pending) {
        if (used_flash) {
            used_engine = 3;
        } else if (try_engine1) {
            if (run_engine1_prep() != 0) return -1;
            // Defer waiting on ev_oz_stats_done so grid H2D overlaps behind the
            // K=3*D score GEMM instead of serializing after it!
            engine1_finish_pending = true;
        } else {
            if (run_engine2_fp64_after_q(N, D) != 0) return -1;
        }
    }

    // 1b. Time-skewed panel 0 H2D (rows [0, skew_h0)) overlapped with attention.
    if (skew_eligible) {
        const int rca = skew_h2d_rows(0, skew_h0, 0);
        if (rca < 0) return -1;
        if (rca == 0) {
            CUDA_CHECK(cudaEventRecord(g_ws.ev_panel_h2d[0], g_ws.stream_grid));
            skew_pending = true;
        }
    }

    // 2a. Full-grid optimistic int24 H2D (when skew is not active)
    if (!skew_pending && use_int24_h2d && i24_ok) {
        if (wait_pchunk_on_grid() != 0) return -1;
        for (size_t c = 0; c < nchunks; ++c) {
            size_t off = c * chunk_elems;
            size_t len = std::min(chunk_elems, g_elems - off);
            int slot = static_cast<int>(c % STAGE_SLOTS);
            if (c >= static_cast<size_t>(STAGE_SLOTS)) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_h2d[slot]));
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
            launch_unpack_int24_to_f32(
                g_ws.d_grid_i24 + off * 3,
                static_cast<float*>(g_ws.d_grid0) + off,
                len,
                g_ws.stream_grid);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.stream_grid));
            if (poll_engine1_finish(false) != 0) return -1;
        }
        if (i24_ok) h2d_done = true;
    }

    // 2b. FP32 H2D fallback (values in (2.0, 4.0] or small grid)
    if (!skew_pending && !h2d_done && !use_fp64_grid) {
        if (full_fp32_h2d() != 0) return -1;
    }

    if (engine1_finish_pending) {
        if (poll_engine1_finish(true) != 0) return -1;
    }

    if (flash_prep_pending) {
        if (finish_flash_cand() != 0) return -1;
        if (used_flash) {
            used_engine = 3;
        } else {
            if (run_engine2_fp64_after_q(N, D) != 0) return -1;
        }
    }

    if (g_ws.profile) hms_h2d_end = host_now_ms();
    if (enqueue_attn_tail(P, N, D, p_elems, steps, &used_split_u, &used_engine, &p_sent_f32, oz_max_p, &stats_ready_on_host) != 0) return -1;
    if (g_ws.profile) cudaEventRecord(ev_t2, g_ws.stream_attn);

    if (!stats_ready_on_host) {
        CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stats_done));
    }
    if (!g_ws.h_stats->all_finite || g_ws.h_stats->max_abs_p > 16.0 || g_ws.h_stats->max_energy > 1e5) {
        use_fp64_grid = true;
    }
    if (g_ws.profile) hms_stats = host_now_ms();

    if (use_fp64_grid) {
        if (full_fp64_h2d() != 0) return -1;
    }

    bool use_int24_d2h = false;

    // 2c. Full-duplex multi-panel time-skewed stencil pipeline (H2D || GPU || D2H).
    if (skew_pending && !use_fp64_grid) {
        const int htiblocks = std::min(1024, static_cast<int>((g_ws.d_ht_cap + 255) / 256));
        const int ba_blocks = htiblocks;
        const int bs_blocks = std::min(256, std::max(1, (N + 255) / 256));
        float* g0f = static_cast<float*>(g_ws.d_grid0);
        float* g1f = static_cast<float*>(g_ws.d_grid1);
        const StencilF32Coefs cf = make_stencil_coefs(dt);
        bool skew_ok_run = true;

        CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_aux, g_ws.ev_attn_done, 0));
        scatter_add_to_ht_kernel<<<bs_blocks, 256, 0, g_ws.stream_aux>>>(
            g_ws.d_energy, g_ws.d_coords, N, W,
            g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap - 1);

        if (skew_mt) ensure_d2h_worker();
        const double hms_p4_0 = host_now_ms();
        const size_t bchunk = d2h_chunk_elems;
        const bool mt_on = (skew_mt != 0);
        uint64_t d2h_seq = 0;
        uint64_t local_tail = 0;
        D2HRingJob local_jobs[D2H_RING_SLOTS] = {};
        if (mt_on) {
            g_ws.d2h_out_grid = out_grid;
            g_ws.d2h_nt_store = nt_store_output;
            g_ws.d2h_abort.store(false, std::memory_order_relaxed);
            g_ws.d2h_err.store(false, std::memory_order_relaxed);
            d2h_seq = g_ws.d2h_head.load(std::memory_order_relaxed);
        }

        auto local_decode_one = [&]() -> int {
            const D2HRingJob& jb = local_jobs[local_tail % D2H_RING_SLOTS];
            CUDA_CHECK(cudaEventSynchronize(jb.ev_ready));
            host_c20_to_f64(
                static_cast<const uint8_t*>(g_ws.h_grid_stage_out[jb.slot]),
                out_grid + jb.out_off, jb.n_elems, nt_store_output);
            ++local_tail;
            return 0;
        };

        auto d2h_wait_free_slot = [&]() -> int {
            if (mt_on) {
                d2h_wait_slot(d2h_seq);
                return g_ws.d2h_err.load(std::memory_order_acquire) ? -1 : 0;
            }
            while (d2h_seq - local_tail >= static_cast<uint64_t>(D2H_RING_SLOTS)) {
                if (local_decode_one() != 0) return -1;
            }
            return 0;
        };

        CUDA_CHECK(cudaMemsetAsync(g_ws.d_ovf_count, 0, sizeof(uint32_t), g_ws.stream_d2h));
        skew_fin = skew_final_buf(g0f, g1f, steps);

        auto abort_mt = [&]() {
            if (mt_on) {
                g_ws.d2h_abort.store(true, std::memory_order_release);
                d2h_wait_all(d2h_seq);
            }
        };
        struct D2HScopeGuard {
            bool active;
            decltype(abort_mt)& fn;
            ~D2HScopeGuard() {
                if (active) {
                    fn();
                    cudaStreamSynchronize(g_ws.stream_d2h);
                }
            }
        } d2h_guard{mt_on, abort_mt};

        auto enqueue_panel_d2h = [&](int row_start, int nrows, cudaEvent_t wait_ev) -> int {
            if (nrows <= 0) return 0;
            const size_t out_off = static_cast<size_t>(row_start) * static_cast<size_t>(W);
            const size_t n_elems = static_cast<size_t>(nrows) * static_cast<size_t>(W);
            const size_t ngroups = n_elems / lf20::GROUP;
            const size_t g_base = out_off / lf20::GROUP;
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_d2h, wait_ev, 0));
            int pblks = std::min(1024, std::max(1, static_cast<int>((ngroups + 255) / 256)));
            pack_f32_to_c20_ovf_kernel<<<pblks, 256, 0, g_ws.stream_d2h>>>(
                skew_fin + out_off,
                g_ws.d_grid_i24_out + g_base * lf20::BYTES_PER_GROUP,
                n_elems,
                g_ws.d_ovf_count, g_ws.d_ovf_idx, g_ws.d_ovf_val,
                static_cast<uint32_t>(g_ws.ovf_cap),
                static_cast<uint32_t>(out_off));
            for (size_t off = 0; off < n_elems; off += bchunk) {
                const size_t len = std::min(bchunk, n_elems - off);
                const size_t ngc = len / lf20::GROUP;
                if (d2h_wait_free_slot() != 0) { abort_mt(); return -1; }
                const int slot = static_cast<int>(d2h_seq % D2H_RING_SLOTS);
                CUDA_CHECK(cudaMemcpyAsync(
                    g_ws.h_grid_stage_out[slot],
                    g_ws.d_grid_i24_out + (g_base + off / lf20::GROUP) * lf20::BYTES_PER_GROUP,
                    ngc * lf20::BYTES_PER_GROUP,
                    cudaMemcpyDeviceToHost,
                    g_ws.stream_d2h));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_d2h_ring[slot], g_ws.stream_d2h));
                D2HRingJob jb{out_off + off, len, slot, g_ws.ev_d2h_ring[slot]};
                if (mt_on) {
                    d2h_push_job(jb, d2h_seq);
                } else {
                    local_jobs[d2h_seq % D2H_RING_SLOTS] = jb;
                }
                ++d2h_seq;
            }
            return 0;
        };

        // Panel 0 (CONE): H2D already queued on stream_grid (ev_panel_h2d[0])
        CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_aux, g_ws.ev_panel_h2d[0], 0));
        if (g_ws.profile) cudaEventRecord(ev_t3, g_ws.stream_aux);
        apply_ht_to_grid32_rows_kernel<<<ba_blocks, 256, 0, g_ws.stream_aux>>>(
            g0f, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap, W, 0, skew_pr[1]);
        if (g_ws.profile) cudaEventRecord(ev_g0, g_ws.stream_aux);
        launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_CONE, 0, skew_pr[1], g_ws.stream_aux);
        CUDA_CHECK(cudaEventRecord(g_ws.ev_panel_done[0], g_ws.stream_aux));

        // Middle panels p = 1..skew_p_mid (PARA) interleaved with H2D(p) and D2H(p-1)
        for (int p = 1; p <= skew_p_mid; ++p) {
            const int r_lo = skew_pr[p];
            const int r_hi = skew_pr[p + 1];
            const int rc = skew_h2d_rows(r_lo, r_hi - r_lo, static_cast<size_t>(r_lo) * W);
            if (rc < 0) {
                abort_mt(); d2h_guard.active = false; if (mt_on) cudaStreamSynchronize(g_ws.stream_d2h);
                return -1;
            }
            if (rc != 0) {
                skew_ok_run = false;
                break;
            }
            cudaEvent_t ev_h = g_ws.ev_panel_h2d[p & 1];
            CUDA_CHECK(cudaEventRecord(ev_h, g_ws.stream_grid));
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_aux, ev_h, 0));
            apply_ht_to_grid32_rows_kernel<<<ba_blocks, 256, 0, g_ws.stream_aux>>>(
                g0f, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap, W, r_lo, r_hi);
            launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_PARA, r_lo, r_hi - r_lo, g_ws.stream_aux);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_panel_done[p], g_ws.stream_aux));

            if (p == 1) {
                if (enqueue_panel_d2h(steps, skew_pr[1] - 2 * steps, g_ws.ev_panel_done[0]) != 0) { abort_mt(); return -1; }
            } else {
                if (enqueue_panel_d2h(skew_pr[p - 1] - steps, skew_pr[p] - skew_pr[p - 1], g_ws.ev_panel_done[p - 1]) != 0) { abort_mt(); return -1; }
            }
            if (!mt_on) {
                while (local_tail < d2h_seq) {
                    if (cudaEventQuery(local_jobs[local_tail % D2H_RING_SLOTS].ev_ready) == cudaSuccess) {
                        if (local_decode_one() != 0) return -1;
                    } else {
                        break;
                    }
                }
            }
        }

        if (!skew_ok_run) {
            if (mt_on) {
                g_ws.d2h_abort.store(true, std::memory_order_release);
                d2h_wait_all(d2h_seq);
                d2h_guard.active = false;
            } else {
                while (local_tail < d2h_seq) {
                    CUDA_CHECK(cudaEventSynchronize(local_jobs[local_tail % D2H_RING_SLOTS].ev_ready));
                    ++local_tail;
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_d2h));
            CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_aux));
            CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_grid));
            skew_pending = false;
            init_ht_kernel<<<htiblocks, 256, 0, g_ws.stream_grid>>>(
                g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap);
            if (use_fp64_grid) {
                if (full_fp64_h2d() != 0) return -1;
            } else {
                if (full_fp32_h2d() != 0) return -1;
                if (use_fp64_grid) {
                    if (full_fp64_h2d() != 0) return -1;
                }
            }
        } else {
            const double hms_launch = host_now_ms();
            if (g_ws.profile) cudaEventRecord(ev_g1, g_ws.stream_aux);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_pm_done, g_ws.stream_aux));
            // Reset hash table BEFORE SKEW_WRAP + ev_r0_done so d_ht_keys/vals
            // are guaranteed clean before d2h_wait_all() returns to the caller.
            init_ht_kernel<<<htiblocks, 256, 0, g_ws.stream_aux>>>(
                g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap);
            launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_WRAP, 0, 0, g_ws.stream_aux);
            if (g_ws.profile) cudaEventRecord(ev_g2, g_ws.stream_aux);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_r0_done, g_ws.stream_aux));
            if (g_ws.profile) cudaEventRecord(ev_t4, g_ws.stream_aux);

            if (enqueue_panel_d2h(skew_pr[skew_p_mid] - steps, H - skew_pr[skew_p_mid],
                                  g_ws.ev_panel_done[skew_p_mid]) != 0) { abort_mt(); return -1; }
            if (enqueue_panel_d2h(0, steps, g_ws.ev_r0_done) != 0) { abort_mt(); return -1; }
            if (enqueue_panel_d2h(H - steps, steps, g_ws.ev_r0_done) != 0) { abort_mt(); return -1; }

            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_count, g_ws.d_ovf_count, sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, g_ws.stream_d2h));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_ovf_cnt, g_ws.stream_d2h));

            if (mt_on) {
                d2h_wait_all(d2h_seq);
                d2h_guard.active = false;
                if (g_ws.d2h_err.load(std::memory_order_acquire)) {
                    cudaStreamSynchronize(g_ws.stream_d2h);
                    return -1;
                }
            } else {
                while (local_tail < d2h_seq) {
                    if (local_decode_one() != 0) return -1;
                }
            }
            CUDA_CHECK(cudaEventSynchronize(g_ws.ev_ovf_cnt));
            const uint32_t ovf_n = *g_ws.h_ovf_count;
            const size_t max_ovf_ok = std::min(g_ws.ovf_cap, std::max<size_t>(4096, g_elems / 32));
            if (ovf_n > 0 && ovf_n <= static_cast<uint32_t>(max_ovf_ok)) {
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_idx, g_ws.d_ovf_idx,
                                           ovf_n * sizeof(uint32_t), cudaMemcpyDeviceToHost, g_ws.stream_d2h));
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_val, g_ws.d_ovf_val,
                                           ovf_n * sizeof(float), cudaMemcpyDeviceToHost, g_ws.stream_d2h));
                CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_d2h));
                for (uint32_t k = 0; k < ovf_n; ++k) {
                    out_grid[g_ws.h_ovf_idx[k]] = static_cast<double>(g_ws.h_ovf_val[k]);
                }
            } else if (ovf_n > static_cast<uint32_t>(max_ovf_ok)) {
                for (size_t c = 0; c < d2h_nchunks; ++c) {
                    size_t off = c * d2h_chunk_elems;
                    size_t len = std::min(d2h_chunk_elems, g_elems - off);
                    CUDA_CHECK(cudaMemcpyAsync(g_ws.h_grid_stage_out[0], skew_fin + off,
                                               len * sizeof(float), cudaMemcpyDeviceToHost, g_ws.stream_d2h));
                    CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_d2h[0], g_ws.stream_d2h));
                    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[0]));
                    host_f32_to_f64(static_cast<const float*>(g_ws.h_grid_stage_out[0]),
                                    out_grid + off, len, nt_store_output);
                }
            }
            use_int24_d2h = true;
            skew_done = true;
            if (g_ws.profile) {
                const double hms1 = host_now_ms();
                float ms_cone = 0.0f, ms_wrap = 0.0f;
                cudaEventElapsedTime(&ms_cone, ev_g0, ev_g1);
                cudaEventElapsedTime(&ms_wrap, ev_g1, ev_g2);
                std::fprintf(stderr,
                    "[SKEW4] p_mid=%d mt=%d h0=%d M=%d ovf=%u | issue=%.2fms cone+para=%.2fms wrap=%.2fms total=%.2fms\n",
                    skew_p_mid, skew_mt, skew_h0, skew_superstep_count(steps), ovf_n,
                    hms_launch - hms_p4_0, ms_cone, ms_wrap, hms1 - hms_p4_0);
            }
        }
    }

    if (!skew_done) {
    if (g_ws.profile) cudaEventRecord(ev_t3, g_ws.stream_grid);

    // 3. Phase 2 & Phase 3 (full-grid path)
    CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_grid, g_ws.ev_attn_done, 0));
    int s_blocks = std::min(256, std::max(1, (N + 255) / 256));

    void* d_final = nullptr;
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

        if (g_elems >= MIN_INT24_GRID_ELEMS) {
            size_t c20_bytes = ((g_elems + lf20::GROUP - 1) / lf20::GROUP) * lf20::BYTES_PER_GROUP + 16;
            if (ensure_dev(g_ws.d_grid_i24, g_ws.d_grid_i24_bytes_cap, c20_bytes) != 0) return -1;
            if (ensure_ovf(std::max<size_t>(4096, g_elems / 64)) != 0) return -1;
            CUDA_CHECK(cudaMemsetAsync(g_ws.d_ovf_count, 0, sizeof(uint32_t), g_ws.stream_grid));
            const size_t ngroups = (g_elems + lf20::GROUP - 1) / lf20::GROUP;
            int pblks = std::min(1024, std::max(1, static_cast<int>((ngroups + 255) / 256)));
            pack_f32_to_c20_ovf_kernel<<<pblks, 256, 0, g_ws.stream_grid>>>(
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
        // Queue the first chunk before blocking on the overflow count so the
        // GPU stream can start D2H immediately after the grid kernels finish.
        const size_t len0 = std::min(d2h_chunk_elems, g_elems);
        const size_t ng0 = (len0 + lf20::GROUP - 1) / lf20::GROUP;
        CUDA_CHECK(cudaMemcpyAsync(
            g_ws.h_grid_stage[0],
            g_ws.d_grid_i24,
            ng0 * lf20::BYTES_PER_GROUP,
            cudaMemcpyDeviceToHost,
            g_ws.stream_grid));
        CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_d2h[0], g_ws.stream_grid));

        CUDA_CHECK(cudaEventSynchronize(g_ws.ev_ovf_cnt));
        uint32_t ovf_n = *g_ws.h_ovf_count;
        const size_t max_ovf_ok = std::min(g_ws.ovf_cap, std::max<size_t>(4096, g_elems / 32));
        if (ovf_n <= static_cast<uint32_t>(max_ovf_ok)) {
            if (ovf_n > 0) {
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_idx, g_ws.d_ovf_idx, ovf_n * sizeof(uint32_t), cudaMemcpyDeviceToHost, g_ws.stream_grid));
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_val, g_ws.d_ovf_val, ovf_n * sizeof(float), cudaMemcpyDeviceToHost, g_ws.stream_grid));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_ovf_cnt, g_ws.stream_grid));
            }
            for (size_t c = 1; c < d2h_nchunks; ++c) {
                size_t off = c * d2h_chunk_elems;
                size_t len = std::min(d2h_chunk_elems, g_elems - off);
                int slot = static_cast<int>(c % STAGE_SLOTS);
                const size_t goff = off / lf20::GROUP;
                const size_t ngc = (len + lf20::GROUP - 1) / lf20::GROUP;
                CUDA_CHECK(cudaMemcpyAsync(
                    g_ws.h_grid_stage[slot],
                    g_ws.d_grid_i24 + goff * lf20::BYTES_PER_GROUP,
                    ngc * lf20::BYTES_PER_GROUP,
                    cudaMemcpyDeviceToHost,
                    g_ws.stream_grid));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_d2h[slot], g_ws.stream_grid));

                size_t poff = (c - 1) * d2h_chunk_elems;
                size_t plen = std::min(d2h_chunk_elems, g_elems - poff);
                int pslot = static_cast<int>((c - 1) % STAGE_SLOTS);
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
                host_c20_to_f64(static_cast<const uint8_t*>(g_ws.h_grid_stage[pslot]), out_grid + poff, plen, nt_store_output);
            }
            {
                size_t poff = (d2h_nchunks - 1) * d2h_chunk_elems;
                size_t plen = std::min(d2h_chunk_elems, g_elems - poff);
                int pslot = static_cast<int>((d2h_nchunks - 1) % STAGE_SLOTS);
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
                host_c20_to_f64(static_cast<const uint8_t*>(g_ws.h_grid_stage[pslot]), out_grid + poff, plen, nt_store_output);
            }
            if (ovf_n > 0) {
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_ovf_cnt));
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
        for (size_t c = 0; c < d2h_nchunks; ++c) {
            size_t off = c * d2h_chunk_elems;
            size_t len = std::min(d2h_chunk_elems, g_elems - off);
            int slot = static_cast<int>(c % STAGE_SLOTS);
            CUDA_CHECK(cudaMemcpyAsync(
                g_ws.h_grid_stage[slot],
                static_cast<const char*>(d_final) + off * elem_sz,
                len * elem_sz,
                cudaMemcpyDeviceToHost,
                g_ws.stream_grid));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_d2h[slot], g_ws.stream_grid));

            if (c >= 1) {
                size_t poff = (c - 1) * d2h_chunk_elems;
                size_t plen = std::min(d2h_chunk_elems, g_elems - poff);
                int pslot = static_cast<int>((c - 1) % STAGE_SLOTS);
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
                if (!use_fp64_grid) {
                    host_f32_to_f64(static_cast<const float*>(g_ws.h_grid_stage[pslot]), out_grid + poff, plen, nt_store_output);
                } else {
                    host_memcpy_omp(out_grid + poff, g_ws.h_grid_stage[pslot], plen * sizeof(double));
                }
            }
        }
        {
            size_t poff = (d2h_nchunks - 1) * d2h_chunk_elems;
            size_t plen = std::min(d2h_chunk_elems, g_elems - poff);
            int pslot = static_cast<int>((d2h_nchunks - 1) % STAGE_SLOTS);
            CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
            if (!use_fp64_grid) {
                host_f32_to_f64(static_cast<const float*>(g_ws.h_grid_stage[pslot]), out_grid + poff, plen, nt_store_output);
            } else {
                host_memcpy_omp(out_grid + poff, g_ws.h_grid_stage[pslot], plen * sizeof(double));
            }
        }
    }
    }  // !skew_done

    CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
    if (g_ws.profile_attn && g_ws.prof_n > 1) {
        std::fprintf(stderr, "[PROFA] N=%d D=%d events=%d\n", N, D, g_ws.prof_n);
        for (int i = 1; i < g_ws.prof_n; ++i) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, g_ws.prof_ev[i-1], g_ws.prof_ev[i]);
            std::fprintf(stderr, "  %2d %-16s %.3f ms\n", i, g_ws.prof_lbl[i], ms);
        }
    }
    std::memcpy(out_energy, g_ws.h_energy_stage, static_cast<size_t>(N) * sizeof(double));

    if (g_ws.profile) {
        float g_cone = 0.0f, g_wrap = 0.0f;
        if (skew_done && ev_g0 && ev_g1 && ev_g2) {
            cudaEventElapsedTime(&g_cone, ev_g0, ev_g1);
            cudaEventElapsedTime(&g_wrap, ev_g1, ev_g2);
        }
        std::fprintf(stderr,
            "[PROF2] total=%.2fms | pre+h2d=%.2f attn_wait=%.2f cone_gpu=%.2f wrap_gpu=%.2f post=%.2f\n",
            host_now_ms() - hms_solve0, hms_h2d_end - hms_solve0,
            hms_stats - hms_h2d_end, g_cone, g_wrap,
            host_now_ms() - hms_stats);
        float ms_h2d_pmc = 0, ms_attn = 0, ms_grid_s23 = 0;
        cudaEventElapsedTime(&ms_h2d_pmc, ev_t0, ev_t1);
        cudaEventElapsedTime(&ms_attn, ev_t1, ev_t2);
        cudaEventElapsedTime(&ms_grid_s23, ev_t3, ev_t4);
        std::fprintf(stderr,
            "[PROF] eng=%d spl=%d i24d=%d ovf=%u N=%d D=%d %dx%d T=%d fp64g=%d | pmc=%.2fms attn=%.2fms s23=%.2fms\n",
            used_engine, used_split_u ? 1 : 0, use_int24_d2h ? 1 : 0,
            use_int24_d2h ? *g_ws.h_ovf_count : 0u,
            N, D, H, W, steps, use_fp64_grid ? 1 : 0,
            ms_h2d_pmc, ms_attn, ms_grid_s23);
    }

    return 0;
}
