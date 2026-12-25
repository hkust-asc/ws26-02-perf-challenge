#include "osoo_flow.h"
#include "osoo_codec.h"
#include "osoo_stencil.cuh"
#include "osoo_attention.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <malloc.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace osoo;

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

static constexpr size_t CHUNK_ELEMS = 262144;
static constexpr size_t SMALL_CHUNK_ELEMS = 131072;
static constexpr int STAGE_SLOTS = 4;
static constexpr int D2H_RING_SLOTS = 8;
static constexpr int MAX_SKEW_PANELS = 16;
static constexpr int MAX_P_CHUNKS = 8;
static constexpr int P_CHUNK_SLOTS = 2;
static constexpr size_t MIN_INT24_GRID_ELEMS = 524288;
static constexpr size_t NT_STORE_MIN_ELEMS = 2000000;
static constexpr size_t MIN_STREAM_P_ELEMS = 131072;
static constexpr int MIN_STREAM_P_CHUNK_ROWS = 128;

struct OsooWorkspace {
    bool initialized = false;
    int cuda_dev = 0;
    int profile = 0;
    int force_engine = 0;   // 0=auto, 1=Engine1(3-slot TC), 2=Engine2(FP64)
    int force_fp64_grid = 0;
    int flash_dmax = -1;    // -1=auto smart routing, >=0=explicit OSOO_FLASH_DMAX override
    int flash64_bn = 32;    // 32 (2 CTAs/SM, 42.5 KB smem) or 64 (1 CTA/SM, 67.3 KB smem)
    int flash_pin_p = 1;    // 1=2-chunk pinned P H2D overlapped with Q GEMM for flash_cand
    float split_u_thr = 7.0f;
    double rel_tol_step = 1.0e-5;
    int tail_kb_override = 0;
    size_t min_i24_elems = MIN_INT24_GRID_ELEMS;
    int i24_nt_mode = 1;    // 0=temporal, 1=NT, 2=auto
    int smem_optin_tiles = -1;

    cublasHandle_t cublas = nullptr;
    cudaStream_t s_h2d = nullptr;
    cudaStream_t s_attn = nullptr;
    cudaStream_t s_aux = nullptr;
    cudaStream_t s_grid = nullptr;
    cudaStream_t s_d2h = nullptr;

    cudaEvent_t ev_coords = nullptr;
    cudaEvent_t ev_cell_ht = nullptr;
    cudaEvent_t ev_oz_stats = nullptr;
    cudaEvent_t ev_attn_done = nullptr;
    cudaEvent_t ev_stats_done = nullptr;
    cudaEvent_t ev_grid_h2d_all = nullptr;
    cudaEvent_t ev_flag_cnt = nullptr;
    cudaEvent_t ev_stage2_cnt = nullptr;
    cudaEvent_t ev_ovf_cnt = nullptr;
    cudaEvent_t ev_pchunk[MAX_P_CHUNKS] = {};
    cudaEvent_t ev_stage_h2d[STAGE_SLOTS] = {};
    cudaEvent_t ev_stage_d2h[STAGE_SLOTS] = {};
    cudaEvent_t ev_d2h_ring[D2H_RING_SLOTS] = {};
    cudaEvent_t ev_panel_h2d[2] = {};
    cudaEvent_t ev_panel_done[MAX_SKEW_PANELS] = {};
    cudaEvent_t ev_wrap_done = nullptr;

    // Pinned host staging
    void* h_grid_in[STAGE_SLOTS] = {};
    void* h_grid_out[D2H_RING_SLOTS] = {};
    size_t h_grid_stage_bytes = 0;
    double* h_pchunk[P_CHUNK_SLOTS] = {nullptr, nullptr};
    size_t h_pchunk_cap = 0;
    char* h_mc_stage = nullptr;
    size_t h_mc_cap = 0;
    double* h_energy_stage = nullptr;
    size_t h_energy_cap = 0;

    AttnStats* h_stats = nullptr;
    Ozaki4Stats* h_oz_stats = nullptr;
    int* h_top_ovf = nullptr;
    int* h_flag_cnt = nullptr;
    int* h_stage2_cnt = nullptr;
    uint32_t* h_ovf_count = nullptr;
    uint32_t* h_ovf_idx = nullptr;
    float* h_ovf_val = nullptr;
    size_t ovf_cap = 0;

    // Device core arrays
    double* d_P = nullptr; size_t d_P_cap = 0;
    double* d_M = nullptr; size_t d_M_cap = 0;
    double* d_Q = nullptr; size_t d_Q_cap = 0;
    int64_t* d_coords = nullptr; size_t d_coords_cap = 0;
    double* d_energy = nullptr; size_t d_energy_cap = 0;

    AttnStats* d_stats = nullptr;
    Ozaki4Stats* d_oz_stats = nullptr;
    int* d_top_ovf = nullptr;
    int* d_flag_cnt = nullptr;
    int* d_stage2_cnt = nullptr;
    int* d_flag_cnt2 = nullptr;

    // Engine 1 (30-bit 6-slot Dyadic Ozaki + 2-plane Split-U)
    half* d_Q6 = nullptr; size_t d_Q6_cap = 0;
    half* d_P6 = nullptr; size_t d_P6_cap = 0;
    half* d_Ph_raw = nullptr; size_t d_Ph_raw_cap = 0;
    half* d_Pl_raw = nullptr; size_t d_Pl_raw_cap = 0;
    double* d_sq = nullptr; size_t d_sq_cap = 0;
    double* d_sp = nullptr; size_t d_sp_cap = 0;
    double* d_q_norm = nullptr; size_t d_q_norm_cap = 0;
    double* d_q_rem = nullptr; size_t d_q_rem_cap = 0;
    double* d_q1_norm = nullptr; size_t d_q1_norm_cap = 0;
    double* d_q2_norm = nullptr; size_t d_q2_norm_cap = 0;
    float* d_S = nullptr; size_t d_S_cap = 0;
    half* d_A_tail_h = nullptr; size_t d_A_tail_h_cap = 0;
    half* d_A_tail_l = nullptr; size_t d_A_tail_l_cap = 0;
    float* d_U_main_chunks = nullptr; size_t d_U_main_chunks_cap = 0;
    float* d_U_corr = nullptr; size_t d_U_corr_cap = 0;
    double* d_row_sum = nullptr; size_t d_row_sum_cap = 0;
    double* d_row_max = nullptr; size_t d_row_max_cap = 0;
    double* d_tail_frac = nullptr; size_t d_tail_frac_cap = 0;
    double* d_drop_bound = nullptr; size_t d_drop_bound_cap = 0;
    TopEntry* d_top_entries = nullptr; size_t d_top_entries_cap = 0;
    uint32_t* d_top_cnt = nullptr; size_t d_top_cnt_cap = 0;
    int* d_flag_idx = nullptr; size_t d_flag_idx_cap = 0;
    int* d_flag_idx2 = nullptr; size_t d_flag_idx2_cap = 0;
    uint8_t* d_row_exact = nullptr; size_t d_row_exact_cap = 0;
    double* d_recomp_part = nullptr; size_t d_recomp_part_cap = 0;

    // Host-batched cuBLAS flag recompute scratch (only if cnt > DEV_RECOMP_MAX)
    double* d_flag_S = nullptr; size_t d_flag_S_cap = 0;
    double* d_flag_Q = nullptr; size_t d_flag_Q_cap = 0;
    double* d_flag_U = nullptr; size_t d_flag_U_cap = 0;

    // FlashAttention scratch (D <= flash_dmax)
    double* d_fshift = nullptr; size_t d_fshift_cap = 0;
    FlashPrep* d_fprep = nullptr;

    // Engine 2 FP64 strip buffers
    double* d_S_strip = nullptr; size_t d_S_strip_cap = 0;
    double* d_U_strip = nullptr; size_t d_U_strip_cap = 0;

    // Unified GPU Cell-Occupancy & Scatter Hash Table
    uint64_t* d_ht_keys = nullptr;
    double* d_ht_vals = nullptr;
    int* d_ht_cnt = nullptr;
    uint8_t* d_ht_bad = nullptr;
    size_t d_ht_cap = 0;
    uint32_t* d_row_slot = nullptr; size_t d_row_slot_cap = 0;

    // Grid buffers
    void* d_grid0 = nullptr;
    void* d_grid1 = nullptr;
    size_t d_grid_bytes_cap = 0;
    uint8_t* d_grid_i24 = nullptr; size_t d_grid_i24_cap = 0;
    uint8_t* d_grid_c20 = nullptr; size_t d_grid_c20_cap = 0;
    uint32_t* d_ovf_count = nullptr;
    uint32_t* d_ovf_idx = nullptr;
    float* d_ovf_val = nullptr;
};

static OsooWorkspace g_ws;

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    static const clk::time_point t0 = clk::now();
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

static inline size_t next_pow2(size_t v) {
    size_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

template <typename T>
static int ensure_dev(T*& ptr, size_t& cap, size_t need) {
    if (need <= cap) return 0;
    size_t ncap = std::max(need, cap ? cap * 2 : need);
    if (ptr) CUDA_CHECK(cudaFree(ptr));
    CUDA_CHECK(cudaMalloc(&ptr, ncap * sizeof(T)));
    cap = ncap;
    return 0;
}

template <typename T>
static int ensure_pinned(T*& ptr, size_t& cap, size_t need) {
    if (need <= cap) return 0;
    size_t ncap = std::max(need, cap ? cap * 2 : need);
    if (ptr) CUDA_CHECK(cudaFreeHost(ptr));
    CUDA_CHECK(cudaHostAlloc(&ptr, ncap * sizeof(T), cudaHostAllocDefault));
    cap = ncap;
    return 0;
}

static int ensure_ovf(size_t need) {
    if (need <= g_ws.ovf_cap) return 0;
    size_t ncap = std::max(need, g_ws.ovf_cap ? g_ws.ovf_cap * 2 : need);
    if (g_ws.d_ovf_idx) CUDA_CHECK(cudaFree(g_ws.d_ovf_idx));
    if (g_ws.d_ovf_val) CUDA_CHECK(cudaFree(g_ws.d_ovf_val));
    if (g_ws.h_ovf_idx) CUDA_CHECK(cudaFreeHost(g_ws.h_ovf_idx));
    if (g_ws.h_ovf_val) CUDA_CHECK(cudaFreeHost(g_ws.h_ovf_val));
    CUDA_CHECK(cudaMalloc(&g_ws.d_ovf_idx, ncap * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_ovf_val, ncap * sizeof(float)));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_ovf_idx, ncap * sizeof(uint32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_ovf_val, ncap * sizeof(float), cudaHostAllocDefault));
    g_ws.ovf_cap = ncap;
    return 0;
}

static void worker_cuda_init(void* user) {
    int dev = *static_cast<int*>(user);
    cudaSetDevice(dev);
}

static int event_ready_poll(void* ev_handle) {
    cudaError_t ce = cudaEventQuery(static_cast<cudaEvent_t>(ev_handle));
    if (ce == cudaSuccess) return 1;
    if (ce == cudaErrorNotReady) return 0;
    return -1;
}

static inline int osoo_smax_for_D(int D) {
    const int d = (D > 0) ? D : 1;
    const double s_need = (d <= 64) ? 512.0 : std::sqrt(16777216.0 / static_cast<double>(d));
    int p = 1;
    while (static_cast<double>(p) < s_need && p < 512) p <<= 1;
    return p;
}

static inline cublasGemmAlgo_t score_gemm_algo(int N) {
    return (N >= 24576) ? static_cast<cublasGemmAlgo_t>(108) : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
}

static inline int choose_tail_kb(int D) {
    if (g_ws.tail_kb_override >= 32) return g_ws.tail_kb_override;
    if (D <= 32) return 32;
    if (D <= 64) return 64;
    if (D <= 96) return 128;
    return 256;
}

static inline int compute_bstrip(int N, int D) {
    const int N_pad = ((N + 7) / 8) * 8;
    const int D_pad = ((D + 7) / 8) * 8;
    const int kb = choose_tail_kb(D);
    const int nchunks = (N_pad + kb - 1) / kb;
    // Per row: d_S (4B*N_pad) + d_A_tail_h/l (4B*N_pad) + d_U_main_chunks+d_U_corr (4B*D_pad*(nchunks+1)) + top (16KB)
    const size_t per_row = static_cast<size_t>(N_pad) * 8 +
                           static_cast<size_t>(nchunks + 1) * D_pad * 4 +
                           static_cast<size_t>(MAX_TOP_PER_ROW) * 4;
    const size_t budget = static_cast<size_t>(8ULL) * 1024 * 1024 * 1024;
    size_t bs = budget / std::max<size_t>(per_row, 1);
    if (bs >= static_cast<size_t>(N)) return N;
    bs = (bs / 256) * 256;
    if (bs < 256) bs = 256;
    return static_cast<int>(std::min<size_t>(bs, static_cast<size_t>(N)));
}

static int ensure_engine1_buffers(int N, int D) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    const int B_strip = compute_bstrip(N, D);
    const int kb = choose_tail_kb(D);
    const int nchunks = (N_pad + kb - 1) / kb;

    if (ensure_dev(g_ws.d_Q6, g_ws.d_Q6_cap, static_cast<size_t>(N) * 6 * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_P6, g_ws.d_P6_cap, static_cast<size_t>(N_pad) * 6 * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_Ph_raw, g_ws.d_Ph_raw_cap, static_cast<size_t>(N_pad) * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_Pl_raw, g_ws.d_Pl_raw_cap, static_cast<size_t>(N_pad) * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_sq, g_ws.d_sq_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_sp, g_ws.d_sp_cap, static_cast<size_t>(N_pad)) != 0) return -1;
    if (ensure_dev(g_ws.d_q_norm, g_ws.d_q_norm_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_q_rem, g_ws.d_q_rem_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_q1_norm, g_ws.d_q1_norm_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_q2_norm, g_ws.d_q2_norm_cap, static_cast<size_t>(N)) != 0) return -1;

    const size_t strip_sn = static_cast<size_t>(B_strip) * N_pad;
    if (ensure_dev(g_ws.d_S, g_ws.d_S_cap, strip_sn) != 0) return -1;
    if (ensure_dev(g_ws.d_A_tail_h, g_ws.d_A_tail_h_cap, strip_sn) != 0) return -1;
    if (ensure_dev(g_ws.d_A_tail_l, g_ws.d_A_tail_l_cap, strip_sn) != 0) return -1;
    if (ensure_dev(g_ws.d_U_main_chunks, g_ws.d_U_main_chunks_cap,
                   static_cast<size_t>(nchunks) * B_strip * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_U_corr, g_ws.d_U_corr_cap,
                   static_cast<size_t>(B_strip) * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_row_sum, g_ws.d_row_sum_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_row_max, g_ws.d_row_max_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_tail_frac, g_ws.d_tail_frac_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_drop_bound, g_ws.d_drop_bound_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_top_entries, g_ws.d_top_entries_cap,
                   static_cast<size_t>(B_strip) * MAX_TOP_PER_ROW) != 0) return -1;
    if (ensure_dev(g_ws.d_top_cnt, g_ws.d_top_cnt_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_flag_idx, g_ws.d_flag_idx_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_flag_idx2, g_ws.d_flag_idx2_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_row_exact, g_ws.d_row_exact_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_recomp_part, g_ws.d_recomp_part_cap,
                   static_cast<size_t>(RECOMP_MAX_PARTIALS) * (D_pad + 2)) != 0) return -1;
    return 0;
}

static int ensure_pchunk_slots(size_t elems_per_slot) {
    if (elems_per_slot <= g_ws.h_pchunk_cap) return 0;
    CUDA_CHECK(cudaStreamSynchronize(g_ws.s_h2d));
    for (int i = 0; i < P_CHUNK_SLOTS; ++i) {
        if (g_ws.h_pchunk[i]) CUDA_CHECK(cudaFreeHost(g_ws.h_pchunk[i]));
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_pchunk[i], elems_per_slot * sizeof(double), cudaHostAllocDefault));
    }
    g_ws.h_pchunk_cap = elems_per_slot;
    return 0;
}

static int plan_p_chunks(int N, int* rows_out) {
    static const double f5[5] = {0.0625, 0.125, 0.1875, 0.25, 0.375};
    static const double f4[4] = {0.25, 0.25, 0.25, 0.25};
    static const double f2[2] = {0.375, 0.625};

    auto try_sched = [&](const double* fr, int k) -> int {
        int acc = 0;
        for (int i = 0; i + 1 < k; ++i) {
            int r = static_cast<int>(static_cast<double>(N) * fr[i]) & ~7;
            if (r < MIN_STREAM_P_CHUNK_ROWS) return 0;
            rows_out[i] = r;
            acc += r;
        }
        int last = N - acc;
        if (last < 8) return 0;
        rows_out[k - 1] = last;
        return k;
    };
    int res = try_sched(f5, 5);
    if (res > 0) return res;
    res = try_sched(f4, 4);
    if (res > 0) return res;
    return try_sched(f2, 2);
}

static int issue_p_chunk(const double* P, int D, int b, const int* rows) {
    int r0 = 0;
    for (int i = 0; i < b; ++i) r0 += rows[i];
    const size_t off = static_cast<size_t>(r0) * D;
    const size_t nb = static_cast<size_t>(rows[b]) * D * sizeof(double);
    const int slot = b % P_CHUNK_SLOTS;
    if (b >= P_CHUNK_SLOTS) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_pchunk[b - P_CHUNK_SLOTS]));
    osoo_stream_copy(g_ws.h_pchunk[slot], P + off, nb, true);
    CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P + off, g_ws.h_pchunk[slot], nb,
                               cudaMemcpyHostToDevice, g_ws.s_h2d));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_pchunk[b], g_ws.s_h2d));
    return 0;
}

static int run_engine2_fp64_after_q(int N, int D, bool scan_p_stats) {
    const int B_strip = std::min(N, 2048);
    if (ensure_dev(g_ws.d_S_strip, g_ws.d_S_strip_cap, static_cast<size_t>(B_strip) * N) != 0) return -1;
    if (ensure_dev(g_ws.d_U_strip, g_ws.d_U_strip_cap, static_cast<size_t>(B_strip) * D) != 0) return -1;

    osoo_init_attn_stats_kernel<<<1, 1, 0, g_ws.s_attn>>>(g_ws.d_stats);
    if (scan_p_stats) {
        const size_t p_elems = static_cast<size_t>(N) * D;
        int sblks = std::min(128, std::max(1, static_cast<int>((p_elems + 255) / 256)));
        osoo_scan_p_stats_kernel<<<sblks, 256, 0, g_ws.s_attn>>>(g_ws.d_P, p_elems, g_ws.d_stats);
    }

    const double one = 1.0, zero = 0.0;
    for (int row0 = 0; row0 < N; row0 += B_strip) {
        int B = std::min(B_strip, N - row0);
        const double* Q_s = g_ws.d_Q + static_cast<size_t>(row0) * D;
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, B, D, &one, g_ws.d_P, D, Q_s, D, &zero, g_ws.d_S_strip, N));
        int threads_sm = (N <= 256) ? 128 : 256;
        osoo_row_softmax_f64_kernel<<<B, threads_sm, 0, g_ws.s_attn>>>(g_ws.d_S_strip, B, N);
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, B, N, &one, g_ws.d_P, D, g_ws.d_S_strip, N, &zero, g_ws.d_U_strip, D));
        int threads_u = (D <= 64) ? 64 : ((D <= 128) ? 128 : 256);
        osoo_row_sum_sq_f64_kernel<<<B, threads_u, 0, g_ws.s_attn>>>(
            g_ws.d_U_strip, g_ws.d_energy + row0, g_ws.d_stats, B, D);
    }
    return 0;
}

static int run_cublas_flag_recompute(const int* d_idx, int cnt, int N, int D) {
    if (cnt <= 0) return 0;
    const size_t max_buf = static_cast<size_t>(16) * 1024 * 1024;
    int batch = static_cast<int>(std::min<long long>(cnt, std::max<long long>(1, max_buf / std::max(N, 1))));
    if (batch < 1) batch = 1;
    if (ensure_dev(g_ws.d_flag_S, g_ws.d_flag_S_cap, static_cast<size_t>(batch) * N) != 0) return -1;
    if (ensure_dev(g_ws.d_flag_Q, g_ws.d_flag_Q_cap, static_cast<size_t>(batch) * D) != 0) return -1;
    if (ensure_dev(g_ws.d_flag_U, g_ws.d_flag_U_cap, static_cast<size_t>(batch) * D) != 0) return -1;

    const double one = 1.0, zero = 0.0;
    for (int b0 = 0; b0 < cnt; b0 += batch) {
        int bc = std::min(batch, cnt - b0);
        int gblks = std::min(1024, std::max(1, (bc * D + 255) / 256));
        osoo_gather_flag_q_kernel<<<gblks, 256, 0, g_ws.s_attn>>>(g_ws.d_Q, d_idx, b0, bc, D, g_ws.d_flag_Q);
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, bc, D, &one, g_ws.d_P, D, g_ws.d_flag_Q, D, &zero, g_ws.d_flag_S, N));
        osoo_row_softmax_f64_kernel<<<bc, 256, 0, g_ws.s_attn>>>(g_ws.d_flag_S, bc, N);
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, bc, N, &one, g_ws.d_P, D, g_ws.d_flag_S, N, &zero, g_ws.d_flag_U, D));
        osoo_flag_energy_kernel<<<bc, 256, 0, g_ws.s_attn>>>(
            g_ws.d_flag_U, d_idx, b0, bc, D, g_ws.d_energy, g_ws.d_row_exact, g_ws.d_stats);
    }
    return 0;
}

static int launch_flash_auto(int N, int D, double sroot, double rinv) {
    if (ensure_dev(g_ws.d_fshift, g_ws.d_fshift_cap, static_cast<size_t>(N)) != 0) return -1;
    osoo_init_attn_stats_kernel<<<1, 1, 0, g_ws.s_attn>>>(g_ws.d_stats);
    osoo_flash_prep_init_kernel<<<1, 1, 0, g_ws.s_attn>>>(g_ws.d_fprep);
    const int nblk = std::min(256, std::max(1, (N + 7) / 8));
    osoo_flash_knorm_kernel<<<nblk, 256, 0, g_ws.s_attn>>>(g_ws.d_P, N, D, g_ws.d_fprep, g_ws.d_stats);
    osoo_flash_rowshift_kernel<<<nblk, 256, 0, g_ws.s_attn>>>(
        g_ws.d_Q, N, D, sroot, g_ws.d_fshift, g_ws.d_fprep, g_ws.d_stats);

    auto launch_tpl = [&](auto dmax_tag, auto bn_tag, auto dstat_tag) -> int {
        constexpr int DMAX = decltype(dmax_tag)::value;
        constexpr int BN = decltype(bn_tag)::value;
        constexpr int DSTAT = decltype(dstat_tag)::value;
        constexpr int BM = 32;
        constexpr int TRT = (DMAX <= 32) ? 8 : 4;
        constexpr int TCT = (BN == 32) ? 2 : 4;
        constexpr int TRU = (DMAX <= 16) ? 2 : 4;
        constexpr int TCU = 4;
        constexpr int TPB = (BM / TRT) * (BN / TCT);
        constexpr size_t smem_b =
            static_cast<size_t>(BM * (DMAX + 1) + BN * (DMAX + 1) + BM * (BN + 1) + 3 * BM) * sizeof(double);
        auto kern = osoo_flash_attn_auto_kernel<DMAX, BM, BN, TRT, TCT, TRU, TCU, DSTAT>;
        if (smem_b > 24576) {
            static bool attr_set = false;
            if (!attr_set) {
                CUDA_CHECK(cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(kern),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared));
                if (smem_b > 49152) {
                    CUDA_CHECK(cudaFuncSetAttribute(
                        reinterpret_cast<const void*>(kern),
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem_b)));
                }
                attr_set = true;
            }
        }
        const int blocks = (N + BM - 1) / BM;
        kern<<<blocks, TPB, smem_b, g_ws.s_attn>>>(
            g_ws.d_Q, g_ws.d_P, N, D, sroot, rinv,
            g_ws.d_fshift, g_ws.d_fprep, g_ws.d_energy, g_ws.d_stats);
        return 0;
    };
    if (D <= 16) {
        if (D == 16) return launch_tpl(std::integral_constant<int, 16>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 16>{});
        return launch_tpl(std::integral_constant<int, 16>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
    }
    if (D <= 32) {
        if (D == 32) return launch_tpl(std::integral_constant<int, 32>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{});
        return launch_tpl(std::integral_constant<int, 32>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
    }
    if (g_ws.flash64_bn == 32) {
        if (D == 64) return launch_tpl(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 64>{});
        return launch_tpl(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 0>{});
    }
    if (D == 64) return launch_tpl(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{});
    return launch_tpl(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 0>{});
}

static int launch_onepass_2plane_softmax(
    int row0, int bs, int N, int N_pad, float thr_u) {
    const int vec_n = N >> 2;
    const int cache_vec = std::max(0, std::min(g_ws.smem_optin_tiles, vec_n));
    const int dyn_bytes = cache_vec * 16;
    if (N > 8192) {
        osoo_splitsm_2plane_kernel<OPS_BIG_THREADS><<<bs, OPS_BIG_THREADS, dyn_bytes, g_ws.s_attn>>>(
            g_ws.d_S, g_ws.d_sq, g_ws.d_sp, g_ws.d_oz_stats, row0, bs, N, N_pad, thr_u,
            g_ws.d_A_tail_h, g_ws.d_A_tail_l, g_ws.d_top_entries, g_ws.d_top_cnt,
            g_ws.d_row_sum, g_ws.d_tail_frac, g_ws.d_drop_bound,
            g_ws.d_top_ovf, g_ws.d_row_max, cache_vec);
    } else {
        osoo_splitsm_2plane_kernel<OPS_SMALL_THREADS><<<bs, OPS_SMALL_THREADS, dyn_bytes, g_ws.s_attn>>>(
            g_ws.d_S, g_ws.d_sq, g_ws.d_sp, g_ws.d_oz_stats, row0, bs, N, N_pad, thr_u,
            g_ws.d_A_tail_h, g_ws.d_A_tail_l, g_ws.d_top_entries, g_ws.d_top_cnt,
            g_ws.d_row_sum, g_ws.d_tail_frac, g_ws.d_drop_bound,
            g_ws.d_top_ovf, g_ws.d_row_max, cache_vec);
    }
    return 0;
}

}  // namespace

extern "C" int osoo_init() {
    if (g_ws.initialized) return 0;

    if (const char* e = std::getenv("OSOO_PROFILE")) g_ws.profile = std::atoi(e);
    if (const char* e = std::getenv("OSOO_FORCE_ENGINE")) g_ws.force_engine = std::atoi(e);
    if (const char* e = std::getenv("OSOO_FORCE_FP64_GRID")) g_ws.force_fp64_grid = std::atoi(e);
    if (const char* e = std::getenv("OSOO_FLASH_DMAX")) g_ws.flash_dmax = std::atoi(e);
    if (const char* e = std::getenv("OSOO_FLASH64_BN")) {
        int v = std::atoi(e);
        if (v == 32 || v == 64) g_ws.flash64_bn = v;
    }
    if (const char* e = std::getenv("OSOO_FLASH_PINP")) g_ws.flash_pin_p = std::atoi(e);
    if (const char* e = std::getenv("OSOO_SPLIT_THR")) {
        float v = static_cast<float>(std::atof(e));
        if (v >= 5.0f && v <= 14.0f) g_ws.split_u_thr = v;
    }
    if (const char* e = std::getenv("OSOO_REL_TOL")) {
        double v = std::atof(e);
        if (v >= 1e-7 && v <= 1e-5) g_ws.rel_tol_step = v;
    }
    if (const char* e = std::getenv("OSOO_TAIL_KB")) g_ws.tail_kb_override = std::atoi(e);
    if (const char* e = std::getenv("OSOO_MIN_I24")) {
        long long v = std::atoll(e);
        if (v >= 0) g_ws.min_i24_elems = static_cast<size_t>(v);
    }
    if (const char* e = std::getenv("OSOO_I24_NT")) g_ws.i24_nt_mode = std::atoi(e);

    mallopt(M_MMAP_THRESHOLD, 128 * 1024 * 1024);
    mallopt(M_TRIM_THRESHOLD, 128 * 1024 * 1024);

    CUDA_CHECK(cudaGetDevice(&g_ws.cuda_dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, g_ws.cuda_dev));
    const int cap_bytes = static_cast<int>(prop.sharedMemPerBlockOptin) - OPS_SMEM_RESERVE;
    g_ws.smem_optin_tiles = (cap_bytes > 16) ? (cap_bytes / 16) : 0;
    if (g_ws.smem_optin_tiles > 0) {
        CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(osoo_splitsm_2plane_kernel<OPS_BIG_THREADS>),
            cudaFuncAttributeMaxDynamicSharedMemorySize, cap_bytes));
        CUDA_CHECK(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(osoo_splitsm_2plane_kernel<OPS_SMALL_THREADS>),
            cudaFuncAttributeMaxDynamicSharedMemorySize, cap_bytes));
    }
    configure_stencil_smem_carveout();

    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.s_h2d, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.s_attn, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.s_aux, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.s_grid, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.s_d2h, cudaStreamNonBlocking));

    auto mk_ev = [](cudaEvent_t* e) -> int {
        CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        return 0;
    };
    if (mk_ev(&g_ws.ev_coords) || mk_ev(&g_ws.ev_cell_ht) || mk_ev(&g_ws.ev_oz_stats) ||
        mk_ev(&g_ws.ev_attn_done) || mk_ev(&g_ws.ev_stats_done) || mk_ev(&g_ws.ev_grid_h2d_all) ||
        mk_ev(&g_ws.ev_flag_cnt) || mk_ev(&g_ws.ev_stage2_cnt) || mk_ev(&g_ws.ev_ovf_cnt) ||
        mk_ev(&g_ws.ev_wrap_done)) return -1;
    for (int i = 0; i < MAX_P_CHUNKS; ++i) if (mk_ev(&g_ws.ev_pchunk[i])) return -1;
    for (int i = 0; i < STAGE_SLOTS; ++i) {
        if (mk_ev(&g_ws.ev_stage_h2d[i]) || mk_ev(&g_ws.ev_stage_d2h[i])) return -1;
    }
    for (int i = 0; i < D2H_RING_SLOTS; ++i) if (mk_ev(&g_ws.ev_d2h_ring[i])) return -1;
    for (int i = 0; i < 2; ++i) if (mk_ev(&g_ws.ev_panel_h2d[i])) return -1;
    for (int i = 0; i < MAX_SKEW_PANELS; ++i) if (mk_ev(&g_ws.ev_panel_done[i])) return -1;

    CUBLAS_CHECK(cublasCreate(&g_ws.cublas));
    CUBLAS_CHECK(cublasSetStream(g_ws.cublas, g_ws.s_attn));

    g_ws.h_grid_stage_bytes = CHUNK_ELEMS * sizeof(double);
    for (int i = 0; i < STAGE_SLOTS; ++i) {
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_grid_in[i], g_ws.h_grid_stage_bytes, cudaHostAllocDefault));
    }
    for (int i = 0; i < D2H_RING_SLOTS; ++i) {
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_grid_out[i], g_ws.h_grid_stage_bytes, cudaHostAllocDefault));
    }
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_stats, sizeof(AttnStats), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_oz_stats, sizeof(Ozaki4Stats), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_top_ovf, sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_flag_cnt, sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_stage2_cnt, sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_ovf_count, sizeof(uint32_t), cudaHostAllocDefault));

    CUDA_CHECK(cudaMalloc(&g_ws.d_stats, sizeof(AttnStats)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_oz_stats, sizeof(Ozaki4Stats)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_top_ovf, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_flag_cnt, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_stage2_cnt, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_flag_cnt2, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_fprep, sizeof(FlashPrep)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_ovf_count, sizeof(uint32_t)));

    g_ws.d_ht_cap = 4096;
    CUDA_CHECK(cudaMalloc(&g_ws.d_ht_keys, g_ws.d_ht_cap * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_ht_vals, g_ws.d_ht_cap * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_ht_cnt, g_ws.d_ht_cap * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_ht_bad, g_ws.d_ht_cap * sizeof(uint8_t)));
    osoo_init_ht_kernel<<<16, 256, 0, g_ws.s_aux>>>(
        g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cnt, g_ws.d_ht_bad, g_ws.d_ht_cap);
    CUDA_CHECK(cudaStreamSynchronize(g_ws.s_aux));

    osoo_pool_init(worker_cuda_init, &g_ws.cuda_dev, event_ready_poll);
    g_ws.initialized = true;
    return 0;
}

extern "C" int osoo_solve(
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
    if (!g_ws.initialized && osoo_init() != 0) return -1;

    struct PoolActiveGuard {
        PoolActiveGuard() { osoo_pool_begin_solve(); }
        ~PoolActiveGuard() { osoo_pool_end_solve(); }
    } pool_guard;

    const double t_start = g_ws.profile ? now_ms() : 0.0;
    const size_t p_elems = static_cast<size_t>(N) * D;
    const size_t m_elems = static_cast<size_t>(D) * D;
    const size_t c_elems = static_cast<size_t>(N) * 2;
    const size_t g_elems = static_cast<size_t>(H) * W;

    // -------------------------------------------------------------------------
    // Fast Path 0: Exact O(N*D) Closed-Form Attention when M == 0
    // -------------------------------------------------------------------------
    double m_max = 0.0;
    int m_fin = 1;
    osoo_scan_matrix_f64(M, m_elems, &m_max, &m_fin);
    bool used_mzero = false;
    double mzero_energy = 0.0;
    double mzero_pmax = 0.0;
    if (m_fin && m_max == 0.0 && N >= 256) {
        int p_fin = 1;
        osoo_mean_p_energy_f64(P, N, D, &mzero_energy, &mzero_pmax, &p_fin);
        if (p_fin) {
            used_mzero = true;
            for (int i = 0; i < N; ++i) out_energy[i] = mzero_energy;
            if (steps == 0) {
                osoo_stream_copy(out_grid, grid, g_elems * sizeof(double), g_elems >= NT_STORE_MIN_ELEMS);
                osoo_scatter_add_cpu(out_grid, out_energy, coords, N, W);
                return 0;
            }
        }
    }

    // Ensure core device buffers
    if (ensure_dev(g_ws.d_coords, g_ws.d_coords_cap, c_elems) != 0) return -1;
    if (ensure_dev(g_ws.d_energy, g_ws.d_energy_cap, static_cast<size_t>(N)) != 0) return -1;
    if (!used_mzero) {
        if (ensure_dev(g_ws.d_P, g_ws.d_P_cap, p_elems) != 0) return -1;
        if (ensure_dev(g_ws.d_M, g_ws.d_M_cap, m_elems) != 0) return -1;
        if (ensure_dev(g_ws.d_Q, g_ws.d_Q_cap, p_elems) != 0) return -1;
    }

    // Ensure unified GPU cell hash table (capacity >= 4*N -> low load factor < 0.25)
    const size_t need_ht = next_pow2(std::max<size_t>(1024, static_cast<size_t>(N) * 4));
    if (need_ht > g_ws.d_ht_cap) {
        CUDA_CHECK(cudaStreamSynchronize(g_ws.s_aux));
        if (g_ws.d_ht_keys) CUDA_CHECK(cudaFree(g_ws.d_ht_keys));
        if (g_ws.d_ht_vals) CUDA_CHECK(cudaFree(g_ws.d_ht_vals));
        if (g_ws.d_ht_cnt) CUDA_CHECK(cudaFree(g_ws.d_ht_cnt));
        if (g_ws.d_ht_bad) CUDA_CHECK(cudaFree(g_ws.d_ht_bad));
        CUDA_CHECK(cudaMalloc(&g_ws.d_ht_keys, need_ht * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&g_ws.d_ht_vals, need_ht * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&g_ws.d_ht_cnt, need_ht * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&g_ws.d_ht_bad, need_ht * sizeof(uint8_t)));
        g_ws.d_ht_cap = need_ht;
        int iblks = std::min(1024, static_cast<int>((need_ht + 255) / 256));
        osoo_init_ht_kernel<<<iblks, 256, 0, g_ws.s_aux>>>(
            g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cnt, g_ws.d_ht_bad, g_ws.d_ht_cap);
    }
    if (ensure_dev(g_ws.d_row_slot, g_ws.d_row_slot_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_pinned(g_ws.h_energy_stage, g_ws.h_energy_cap, static_cast<size_t>(N)) != 0) return -1;

    const size_t p_bytes = p_elems * sizeof(double);
    const size_t m_bytes = m_elems * sizeof(double);
    const size_t c_bytes = c_elems * sizeof(int64_t);
    if (ensure_pinned(g_ws.h_mc_stage, g_ws.h_mc_cap, m_bytes + c_bytes) != 0) return -1;

    // -------------------------------------------------------------------------
    // Attention Engine Selection
    // -------------------------------------------------------------------------
    const bool flash_cand = (!used_mzero) && (g_ws.force_engine == 0) && (N >= 4096) &&
                            (D <= std::min(64, (g_ws.flash_dmax >= 0) ? g_ws.flash_dmax : 64));
    bool try_engine1 = (!used_mzero) && (!flash_cand) && (D <= 256) &&
                       (g_ws.force_engine != 2) &&
                       ((g_ws.force_engine == 1) || (N >= 1536));
    int pch_n = 0;
    int pch_rows[MAX_P_CHUNKS] = {};
    bool stream_p = false;
    if (try_engine1 && p_elems >= MIN_STREAM_P_ELEMS && compute_bstrip(N, D) == N) {
        pch_n = plan_p_chunks(N, pch_rows);
        stream_p = (pch_n >= 2);
    }

    // Send M and coords immediately via pinned buffer; build GPU cell HT on s_aux!
    std::memcpy(g_ws.h_mc_stage, M, m_bytes);
    std::memcpy(g_ws.h_mc_stage + m_bytes, coords, c_bytes);
    if (!used_mzero) {
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_M, g_ws.h_mc_stage, m_bytes,
                                   cudaMemcpyHostToDevice, g_ws.s_h2d));
    }
    CUDA_CHECK(cudaMemcpyAsync(g_ws.d_coords, g_ws.h_mc_stage + m_bytes, c_bytes,
                               cudaMemcpyHostToDevice, g_ws.s_h2d));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_coords, g_ws.s_h2d));

    // Build unified GPU cell-occupancy hash table asynchronously on s_aux (< 15 us!)
    CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_aux, g_ws.ev_coords, 0));
    {
        const int bblks = std::min(256, std::max(1, (N + 255) / 256));
        osoo_build_cell_ht_kernel<<<bblks, 256, 0, g_ws.s_aux>>>(
            g_ws.d_coords, N, W, g_ws.d_ht_keys, g_ws.d_ht_cnt, g_ws.d_row_slot, g_ws.d_ht_cap - 1);
        CUDA_CHECK(cudaEventRecord(g_ws.ev_cell_ht, g_ws.s_aux));
    }

    // -------------------------------------------------------------------------
    // Stage 1: Launch Attention Prologue (Streamed-P + 3-Slot Score GEMM or Flash/Engine2)
    // -------------------------------------------------------------------------
    const double sroot_d = std::sqrt(static_cast<double>(D));
    const double rinv_d = 1.0 / sroot_d;
    const double alpha_q = flash_cand ? 1.0 : rinv_d;
    const double dzero = 0.0;
    const float fone = 1.0f, fzero = 0.0f;

    int used_engine = used_mzero ? 0 : 2;
    bool s_precomputed = false;
    bool used_engine1_split = false;
    int D_pad = ((D + 7) / 8) * 8;
    int N_pad = ((N + 7) / 8) * 8;
    int K6 = 6 * D_pad;
    const double S_max_d = static_cast<double>(osoo_smax_for_D(D));
    const cublasGemmAlgo_t s_algo = score_gemm_algo(N);

    auto enqueue_engine1_pipeline = [&]() -> int {
        used_engine = 1;
        used_engine1_split = true;
        const int B_strip = compute_bstrip(N, D);
        const float thr_u = g_ws.split_u_thr;
        const double tail_scale = std::exp(-static_cast<double>(thr_u));
        const int tail_kb = choose_tail_kb(D);
        const int tail_chunks = (N_pad + tail_kb - 1) / tail_kb;
        const int tail_kb_eff = std::min(tail_kb, N_pad);
        const double u32 = 5.9604644775390625e-8;
        const double kb_f = static_cast<double>(tail_kb_eff);
        const double np_f = static_cast<double>(N_pad);
        const double gamma_kb = (kb_f * u32) / (1.0 - kb_f * u32);
        const double gamma_np = (np_f * u32) / std::max(1e-6, 1.0 - np_f * u32);
        // Certified 2-plane FP16+FP16 tail bound (chunked Ph*Ah + unchunked 2^-11 Pl*Ah + 2^-12 Ph*Al)
        const double tail_err_coeff =
            1.25 * gamma_kb +
            (1.0 / 2048.0 + 1.0 / 4096.0) * (gamma_np + u32) +
            4.0e-7;
        const double rel_tol_e = (steps > 0) ? g_ws.rel_tol_step : 1.0e-5;

        osoo_init_attn_stats_kernel<<<1, 1, 0, g_ws.s_attn>>>(g_ws.d_stats);
        CUDA_CHECK(cudaMemsetAsync(g_ws.d_top_ovf, 0, sizeof(int), g_ws.s_attn));
        CUDA_CHECK(cudaMemsetAsync(g_ws.d_flag_cnt, 0, sizeof(int), g_ws.s_attn));
        CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_attn, g_ws.ev_cell_ht, 0));

        const int M1 = D_pad;
        const int n_full = N_pad / tail_kb;
        const int k_rem = N_pad - n_full * tail_kb;
        const float lam_pl = 1.0f / 2048.0f;
        const float lam_al = 1.0f / 4096.0f;

        for (int row0 = 0; row0 < N; row0 += B_strip) {
            const int bs = std::min(B_strip, N - row0);
            if (!s_precomputed) {
                const half* Qr = g_ws.d_Q6 + static_cast<size_t>(row0) * K6;
                CUBLAS_CHECK(cublasGemmEx(
                    g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    N_pad, bs, K6, &fone,
                    g_ws.d_P6, CUDA_R_16F, K6,
                    Qr, CUDA_R_16F, K6, &fzero,
                    g_ws.d_S, CUDA_R_32F, N_pad,
                    CUBLAS_COMPUTE_32F, s_algo));
            }

            if (launch_onepass_2plane_softmax(row0, bs, N, N_pad, thr_u) != 0) return -1;

            // Tail GEMM 1: Chunked Ph_raw * A_tail_h -> d_U_main_chunks ([nchunks, bs, D_pad])
            const long long chunk_stride = static_cast<long long>(M1) * bs;
            if (n_full > 0) {
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    M1, bs, tail_kb, &fone,
                    g_ws.d_Ph_raw, CUDA_R_16F, M1,
                    static_cast<long long>(tail_kb) * M1,
                    g_ws.d_A_tail_h, CUDA_R_16F, N_pad,
                    static_cast<long long>(tail_kb),
                    &fzero,
                    g_ws.d_U_main_chunks, CUDA_R_32F, M1, chunk_stride,
                    n_full, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            if (k_rem > 0) {
                const size_t k0 = static_cast<size_t>(n_full) * tail_kb;
                CUBLAS_CHECK(cublasGemmEx(
                    g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    M1, bs, k_rem, &fone,
                    g_ws.d_Ph_raw + k0 * M1, CUDA_R_16F, M1,
                    g_ws.d_A_tail_h + k0, CUDA_R_16F, N_pad,
                    &fzero,
                    g_ws.d_U_main_chunks + static_cast<size_t>(n_full) * chunk_stride,
                    CUDA_R_32F, M1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }

            // Tail GEMM 2 & 3: Unchunked full-K correction GEMMs directly into [bs, D_pad] d_U_corr!
            CUBLAS_CHECK(cublasGemmEx(
                g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                M1, bs, N_pad, &lam_pl,
                g_ws.d_Pl_raw, CUDA_R_16F, M1,
                g_ws.d_A_tail_h, CUDA_R_16F, N_pad,
                &fzero,
                g_ws.d_U_corr, CUDA_R_32F, M1,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(
                g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                M1, bs, N_pad, &lam_al,
                g_ws.d_Ph_raw, CUDA_R_16F, M1,
                g_ws.d_A_tail_l, CUDA_R_16F, N_pad,
                &fone,
                g_ws.d_U_corr, CUDA_R_32F, M1,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            osoo_sparse_u_top_kernel<<<(bs + 7) / 8, 256, 0, g_ws.s_attn>>>(
                g_ws.d_P, g_ws.d_Q, g_ws.d_U_main_chunks, g_ws.d_U_corr,
                g_ws.d_top_entries, g_ws.d_top_cnt,
                g_ws.d_row_sum, g_ws.d_tail_frac, g_ws.d_drop_bound, g_ws.d_row_max,
                g_ws.d_q_norm, g_ws.d_q_rem, g_ws.d_q1_norm, g_ws.d_q2_norm, g_ws.d_oz_stats,
                tail_scale, tail_err_coeff, 0.85, rel_tol_e,
                tail_chunks, chunk_stride,
                g_ws.d_energy + row0, g_ws.d_flag_idx, g_ws.d_flag_cnt, g_ws.d_row_exact,
                g_ws.d_row_slot, g_ws.d_ht_cnt, g_ws.d_stats,
                row0, N, bs, D, D_pad);
        }

        // 2-Stage all-80-SM device-driven exact FP64 recompute for 1..512 flagged rows!
        osoo_recompute_flagged_s1_kernel<<<256, 256, 0, g_ws.s_attn>>>(
            g_ws.d_P, g_ws.d_Q, g_ws.d_flag_idx, g_ws.d_flag_cnt, g_ws.d_oz_stats,
            g_ws.d_recomp_part, N, D, D_pad);
        osoo_recompute_flagged_s2_kernel<<<DEV_RECOMP_MAX, 128, 0, g_ws.s_attn>>>(
            g_ws.d_flag_idx, g_ws.d_flag_cnt, g_ws.d_oz_stats, g_ws.d_recomp_part,
            g_ws.d_energy, g_ws.d_row_exact, g_ws.d_stats, N, D, D_pad);

        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_flag_cnt, g_ws.d_flag_cnt, sizeof(int),
                                   cudaMemcpyDeviceToHost, g_ws.s_attn));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_top_ovf, g_ws.d_top_ovf, sizeof(int),
                                   cudaMemcpyDeviceToHost, g_ws.s_attn));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_stats, g_ws.d_stats, sizeof(AttnStats),
                                   cudaMemcpyDeviceToHost, g_ws.s_attn));
        CUDA_CHECK(cudaEventRecord(g_ws.ev_flag_cnt, g_ws.s_attn));
        return 0;
    };

    if (used_mzero) {
        const int fblks = std::min(256, std::max(1, (N + 255) / 256));
        osoo_fill_const_f64_kernel<<<fblks, 256, 0, g_ws.s_attn>>>(g_ws.d_energy, N, mzero_energy);
        osoo_init_attn_stats_kernel<<<1, 1, 0, g_ws.s_attn>>>(g_ws.d_stats);
        CUDA_CHECK(cudaEventRecord(g_ws.ev_attn_done, g_ws.s_attn));
    } else if (stream_p) {
        if (ensure_engine1_buffers(N, D) != 0) return -1;
        int maxrows = 0;
        for (int b = 0; b < pch_n; ++b) maxrows = std::max(maxrows, pch_rows[b]);
        if (ensure_pchunk_slots(static_cast<size_t>(maxrows) * D) != 0) return -1;
        if (issue_p_chunk(P, D, 0, pch_rows) != 0) return -1;

        osoo_init_oz4_stats_kernel<<<1, 1, 0, g_ws.s_attn>>>(g_ws.d_oz_stats);
        int r0 = 0;
        int issued = 1;
        for (int b = 0; b < pch_n; ++b) {
            const int rb = pch_rows[b];
            const int rb_pad = (b + 1 == pch_n) ? (N_pad - r0) : rb;
            const int nq_pad = r0 + rb_pad;
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_attn, g_ws.ev_pchunk[b], 0));

            CUBLAS_CHECK(cublasDgemm(
                g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                D, rb, D, &alpha_q, g_ws.d_M, D,
                g_ws.d_P + static_cast<size_t>(r0) * D, D,
                &dzero, g_ws.d_Q + static_cast<size_t>(r0) * D, D));

            const int pblks = (rb + rb_pad + 7) / 8;
            osoo_prep_oz6_kernel<<<pblks, 256, 0, g_ws.s_attn>>>(
                g_ws.d_Q, g_ws.d_P, N, N_pad, D, D_pad, S_max_d,
                g_ws.d_Q6, g_ws.d_P6, g_ws.d_Ph_raw, g_ws.d_Pl_raw, g_ws.d_sq, g_ws.d_sp,
                g_ws.d_q_norm, g_ws.d_q_rem, g_ws.d_q1_norm, g_ws.d_q2_norm, g_ws.d_oz_stats,
                r0, rb, r0, rb_pad);

            if (r0 > 0) {
                CUBLAS_CHECK(cublasGemmEx(
                    g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    rb_pad, r0, K6, &fone,
                    g_ws.d_P6 + static_cast<size_t>(r0) * K6, CUDA_R_16F, K6,
                    g_ws.d_Q6, CUDA_R_16F, K6, &fzero,
                    g_ws.d_S + r0, CUDA_R_32F, N_pad,
                    CUBLAS_COMPUTE_32F, s_algo));
            }
            CUBLAS_CHECK(cublasGemmEx(
                g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                nq_pad, rb, K6, &fone,
                g_ws.d_P6, CUDA_R_16F, K6,
                g_ws.d_Q6 + static_cast<size_t>(r0) * K6, CUDA_R_16F, K6, &fzero,
                g_ws.d_S + static_cast<size_t>(r0) * N_pad, CUDA_R_32F, N_pad,
                CUBLAS_COMPUTE_32F, s_algo));

            while (issued <= b + 1 && issued < pch_n) {
                if (issue_p_chunk(P, D, issued, pch_rows) != 0) return -1;
                ++issued;
            }
            r0 += rb;
        }
        osoo_finalize_oz4_stats_kernel<<<1, 1, 0, g_ws.s_attn>>>(g_ws.d_oz_stats);
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_oz_stats, g_ws.d_oz_stats, sizeof(Ozaki4Stats),
                                   cudaMemcpyDeviceToHost, g_ws.s_attn));
        s_precomputed = true;
        if (enqueue_engine1_pipeline() != 0) return -1;
    } else {
        if (flash_cand && g_ws.flash_pin_p && p_elems >= MIN_STREAM_P_ELEMS) {
            int frows[2];
            frows[0] = (N / 2) & ~7;
            frows[1] = N - frows[0];
            if (frows[0] >= 8 && frows[1] >= 8) {
                const size_t max_f = static_cast<size_t>(std::max(frows[0], frows[1])) * D;
                if (ensure_pchunk_slots(max_f) != 0) return -1;
                if (issue_p_chunk(P, D, 0, frows) != 0) return -1;
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_attn, g_ws.ev_pchunk[0], 0));
                CUBLAS_CHECK(cublasDgemm(
                    g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    D, frows[0], D, &alpha_q, g_ws.d_M, D, g_ws.d_P, D, &dzero, g_ws.d_Q, D));
                if (issue_p_chunk(P, D, 1, frows) != 0) return -1;
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_attn, g_ws.ev_pchunk[1], 0));
                CUBLAS_CHECK(cublasDgemm(
                    g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    D, frows[1], D, &alpha_q, g_ws.d_M, D,
                    g_ws.d_P + static_cast<size_t>(frows[0]) * D, D,
                    &dzero, g_ws.d_Q + static_cast<size_t>(frows[0]) * D, D));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, P, p_bytes, cudaMemcpyHostToDevice, g_ws.s_h2d));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_pchunk[0], g_ws.s_h2d));
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_attn, g_ws.ev_pchunk[0], 0));
                CUBLAS_CHECK(cublasDgemm(
                    g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    D, N, D, &alpha_q, g_ws.d_M, D, g_ws.d_P, D, &dzero, g_ws.d_Q, D));
            }
        } else {
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, P, p_bytes, cudaMemcpyHostToDevice, g_ws.s_h2d));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_pchunk[0], g_ws.s_h2d));
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_attn, g_ws.ev_pchunk[0], 0));
            CUBLAS_CHECK(cublasDgemm(
                g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                D, N, D, &alpha_q, g_ws.d_M, D, g_ws.d_P, D, &dzero, g_ws.d_Q, D));
        }

        if (flash_cand) {
            if (launch_flash_auto(N, D, sroot_d, rinv_d) != 0) return -1;
            used_engine = 3;
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_stats, g_ws.d_stats, sizeof(AttnStats),
                                       cudaMemcpyDeviceToHost, g_ws.s_attn));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stats_done, g_ws.s_attn));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_attn_done, g_ws.s_attn));
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_energy_stage, g_ws.d_energy,
                                       static_cast<size_t>(N) * sizeof(double),
                                       cudaMemcpyDeviceToHost, g_ws.s_attn));
        } else if (try_engine1) {
            if (ensure_engine1_buffers(N, D) != 0) return -1;
            osoo_init_oz4_stats_kernel<<<1, 1, 0, g_ws.s_attn>>>(g_ws.d_oz_stats);
            const int pblks = (N + N_pad + 7) / 8;
            osoo_prep_oz6_kernel<<<pblks, 256, 0, g_ws.s_attn>>>(
                g_ws.d_Q, g_ws.d_P, N, N_pad, D, D_pad, S_max_d,
                g_ws.d_Q6, g_ws.d_P6, g_ws.d_Ph_raw, g_ws.d_Pl_raw, g_ws.d_sq, g_ws.d_sp,
                g_ws.d_q_norm, g_ws.d_q_rem, g_ws.d_q1_norm, g_ws.d_q2_norm, g_ws.d_oz_stats,
                0, N, 0, N_pad);
            osoo_finalize_oz4_stats_kernel<<<1, 1, 0, g_ws.s_attn>>>(g_ws.d_oz_stats);
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_oz_stats, g_ws.d_oz_stats, sizeof(Ozaki4Stats),
                                       cudaMemcpyDeviceToHost, g_ws.s_attn));
            if (enqueue_engine1_pipeline() != 0) return -1;
        } else {
            if (run_engine2_fp64_after_q(N, D, true) != 0) return -1;
            used_engine = 2;
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_stats, g_ws.d_stats, sizeof(AttnStats),
                                       cudaMemcpyDeviceToHost, g_ws.s_attn));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stats_done, g_ws.s_attn));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_attn_done, g_ws.s_attn));
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_energy_stage, g_ws.d_energy,
                                       static_cast<size_t>(N) * sizeof(double),
                                       cudaMemcpyDeviceToHost, g_ws.s_attn));
        }
    }

    // -------------------------------------------------------------------------
    // Prepare Grid Memory & Overlap Grid H2D with Attention!
    // -------------------------------------------------------------------------
    const bool try_fp32_grid = (!g_ws.force_fp64_grid) && (steps <= 4000) &&
                               (dt >= 0.0) && (dt <= 0.25) && std::isfinite(dt);
    bool use_fp64_grid = !try_fp32_grid;
    if (used_mzero && (mzero_pmax > 16.0 || mzero_energy > 1e5)) use_fp64_grid = true;

    const bool use_i24_h2d = (!use_fp64_grid) && (steps > 0) && (g_elems >= g_ws.min_i24_elems);
    const bool nt_out = (g_elems >= NT_STORE_MIN_ELEMS);
    const size_t min_grid_bytes = g_elems * (use_fp64_grid ? sizeof(double) : sizeof(float));
    if (steps > 0 && min_grid_bytes > g_ws.d_grid_bytes_cap) {
        size_t ncap = std::max(min_grid_bytes, g_ws.d_grid_bytes_cap * 2);
        if (g_ws.d_grid0) CUDA_CHECK(cudaFree(g_ws.d_grid0));
        if (g_ws.d_grid1) CUDA_CHECK(cudaFree(g_ws.d_grid1));
        CUDA_CHECK(cudaMalloc(&g_ws.d_grid0, ncap));
        CUDA_CHECK(cudaMalloc(&g_ws.d_grid1, ncap));
        g_ws.d_grid_bytes_cap = ncap;
    }
    if (use_i24_h2d) {
        const size_t c20_bytes = ((g_elems + osoo_codec::C20_GROUP - 1) / osoo_codec::C20_GROUP)
                                 * osoo_codec::C20_BYTES_PER_GROUP + 16;
        const size_t i24_bytes = g_elems * 3 + 16;
        if (ensure_dev(g_ws.d_grid_i24, g_ws.d_grid_i24_cap, i24_bytes) != 0) return -1;
        if (ensure_dev(g_ws.d_grid_c20, g_ws.d_grid_c20_cap, c20_bytes) != 0) return -1;
        if (ensure_ovf(std::max<size_t>(4096, g_elems / 64)) != 0) return -1;
    }

    // Refined Skew Decision: require 3*steps + 48 <= H for B-panel skew (wins on 1536^2 T=295 while
    // skipping 1024^2 T=400..640) and 12*steps <= H for 6-panel overlap (covers 2048^2 T=160).
    const bool is_diff_bpanel = use_i24_h2d && (N < 1536) && (g_elems >= 1000000) &&
                                (steps >= 32) && ((W & 7) == 0) &&
                                (static_cast<int64_t>(3) * steps + 48 <= H);
    const bool is_attn_2skew = use_i24_h2d && (!is_diff_bpanel) && (N >= 1536) &&
                               (g_elems >= 1000000) && (steps >= 32) && ((W & 7) == 0) &&
                               (static_cast<int64_t>(4) * steps <= H);

    size_t h2d_chunk = (g_elems <= 1500000) ? SMALL_CHUNK_ELEMS :
                       (is_diff_bpanel && H >= 12 * steps && g_elems <= 4500000 ? 65536 : SMALL_CHUNK_ELEMS);
    size_t d2h_chunk = h2d_chunk;
    size_t h2d_slot_seq = 0;
    bool i24_ok = true;
    bool h2d_all_done = false;
    bool bpanel_p0_done = false;

    int skew_pr[MAX_SKEW_PANELS + 1] = {};
    int skew_p_mid = 0;
    int skew_h0 = 0;
    if (is_diff_bpanel) {
        const int min_h0 = ((2 * steps + 16 + 31) / 32) * 32;
        skew_h0 = min_h0;
        const int rem_h = H - skew_h0;
        const bool high_ratio = (static_cast<int64_t>(H) >= static_cast<int64_t>(12) * steps);
        int req_p = high_ratio ? 6 : 2;
        int max_p = std::max(1, rem_h / 64);
        req_p = std::min(req_p, std::min(max_p, MAX_SKEW_PANELS - 1));
        skew_pr[0] = 0;
        skew_pr[1] = skew_h0;
        int prev = skew_h0, p_cnt = 0;
        for (int p = 1; p < req_p; ++p) {
            int target = skew_h0 + static_cast<int>((static_cast<int64_t>(rem_h) * p) / req_p);
            target = (target / 32) * 32;
            if (target < prev + 32) target = prev + 32;
            if (H - target < 32) break;
            skew_pr[p_cnt + 2] = target;
            prev = target;
            ++p_cnt;
        }
        skew_pr[p_cnt + 2] = H;
        skew_p_mid = p_cnt + 1;
    }

    auto h2d_i24_rows = [&](int first_row, int nrows) -> int {
        if (nrows <= 0) return 0;
        const size_t base_off = static_cast<size_t>(first_row) * W;
        const size_t elems = static_cast<size_t>(nrows) * W;
        const double* src = grid + base_off;
        for (size_t soff = 0; soff < elems;) {
            const size_t len = std::min(h2d_chunk, elems - soff);
            const size_t seq = h2d_slot_seq++;
            const int slot = static_cast<int>(seq % STAGE_SLOTS);
            if (seq >= static_cast<size_t>(STAGE_SLOTS)) {
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_h2d[slot]));
            }
            double cmax = 0.0;
            int cfin = 1;
            osoo_encode_f64_to_i24_scan(
                src + soff, static_cast<uint8_t*>(g_ws.h_grid_in[slot]),
                len, &cmax, &cfin, g_ws.i24_nt_mode);
            if (!cfin) { use_fp64_grid = true; i24_ok = false; return 1; }
            if (cmax > 2.0) {
                i24_ok = false;
                if (cmax > 4.0) use_fp64_grid = true;
                return 1;
            }
            const size_t off = base_off + soff;
            CUDA_CHECK(cudaMemcpyAsync(
                g_ws.d_grid_i24 + off * 3, g_ws.h_grid_in[slot], len * 3,
                cudaMemcpyHostToDevice, g_ws.s_grid));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.s_grid));
            soff += len;
        }
        const int ublks = std::min(1024, std::max(1, static_cast<int>(((elems >> 2) + 255) / 256)));
        osoo_unpack_i24_kernel<<<ublks, 256, 0, g_ws.s_grid>>>(
            g_ws.d_grid_i24 + base_off * 3, static_cast<float*>(g_ws.d_grid0) + base_off, elems);
        return 0;
    };

    auto full_fp32_h2d = [&]() -> int {
        CUDA_CHECK(cudaStreamSynchronize(g_ws.s_grid));
        bool ok32 = true;
        size_t nch = (g_elems + SMALL_CHUNK_ELEMS - 1) / SMALL_CHUNK_ELEMS;
        for (size_t c = 0; c < nch; ++c) {
            size_t off = c * SMALL_CHUNK_ELEMS;
            size_t len = std::min(SMALL_CHUNK_ELEMS, g_elems - off);
            int slot = static_cast<int>(c % STAGE_SLOTS);
            if (c >= static_cast<size_t>(STAGE_SLOTS)) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_h2d[slot]));
            double cmax = 0.0; int cfin = 1;
            osoo_encode_f64_to_f32_scan(grid + off, static_cast<float*>(g_ws.h_grid_in[slot]), len, &cmax, &cfin);
            if (!cfin || cmax > 4.0) { ok32 = false; use_fp64_grid = true; break; }
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<float*>(g_ws.d_grid0) + off, g_ws.h_grid_in[slot],
                len * sizeof(float), cudaMemcpyHostToDevice, g_ws.s_grid));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.s_grid));
        }
        if (ok32) {
            CUDA_CHECK(cudaEventRecord(g_ws.ev_grid_h2d_all, g_ws.s_grid));
            h2d_all_done = true;
        }
        return 0;
    };

    auto full_fp64_h2d = [&]() -> int {
        CUDA_CHECK(cudaStreamSynchronize(g_ws.s_grid));
        const size_t need64 = g_elems * sizeof(double);
        if (need64 > g_ws.d_grid_bytes_cap) {
            size_t ncap = std::max(need64, g_ws.d_grid_bytes_cap * 2);
            if (g_ws.d_grid0) CUDA_CHECK(cudaFree(g_ws.d_grid0));
            if (g_ws.d_grid1) CUDA_CHECK(cudaFree(g_ws.d_grid1));
            CUDA_CHECK(cudaMalloc(&g_ws.d_grid0, ncap));
            CUDA_CHECK(cudaMalloc(&g_ws.d_grid1, ncap));
            g_ws.d_grid_bytes_cap = ncap;
        }
        size_t nch = (g_elems + SMALL_CHUNK_ELEMS - 1) / SMALL_CHUNK_ELEMS;
        for (size_t c = 0; c < nch; ++c) {
            size_t off = c * SMALL_CHUNK_ELEMS;
            size_t len = std::min(SMALL_CHUNK_ELEMS, g_elems - off);
            int slot = static_cast<int>(c % STAGE_SLOTS);
            if (c >= static_cast<size_t>(STAGE_SLOTS)) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_h2d[slot]));
            osoo_stream_copy(g_ws.h_grid_in[slot], grid + off, len * sizeof(double), false);
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<double*>(g_ws.d_grid0) + off, g_ws.h_grid_in[slot],
                len * sizeof(double), cudaMemcpyHostToDevice, g_ws.s_grid));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.s_grid));
        }
        CUDA_CHECK(cudaEventRecord(g_ws.ev_grid_h2d_all, g_ws.s_grid));
        h2d_all_done = true;
        return 0;
    };

    // Start Grid H2D immediately on s_grid while GPU runs attention!
    if (steps > 0) {
        if (is_diff_bpanel) {
            int rc = h2d_i24_rows(0, skew_h0);
            if (rc < 0) return -1;
            if (rc == 0) {
                CUDA_CHECK(cudaEventRecord(g_ws.ev_panel_h2d[0], g_ws.s_grid));
                bpanel_p0_done = true;
            }
        } else if (use_i24_h2d) {
            int rc = h2d_i24_rows(0, H);
            if (rc < 0) return -1;
            if (rc == 0) {
                CUDA_CHECK(cudaEventRecord(g_ws.ev_grid_h2d_all, g_ws.s_grid));
                h2d_all_done = true;
            }
        }
        if (!bpanel_p0_done && !h2d_all_done && !use_fp64_grid) {
            if (full_fp32_h2d() != 0) return -1;
        }
    }

    // -------------------------------------------------------------------------
    // Stage 2: Single Host Sync to Verify Attention Status & Rare Fallback / >256 Flags
    // -------------------------------------------------------------------------
    if (used_engine1_split) {
        CUDA_CHECK(cudaEventSynchronize(g_ws.ev_flag_cnt));
        const Ozaki4Stats& st = *g_ws.h_oz_stats;
        const int fcnt = *g_ws.h_flag_cnt;
        const int tovf = *g_ws.h_top_ovf;
        if (g_ws.profile) {
            std::fprintf(stderr, "[OZ6] N=%d D=%d ok=%d trunc=%.3e ulp=%.3e err=%.3e mqmp=%.2f\n",
                         N, D, st.ok, st.trunc_S_bound, st.f32ulp_S_bound, st.err_S_bound,
                         st.max_q_norm * st.max_p_norm);
            std::fprintf(stderr, "[FLAGS] N=%d D=%d flag_cnt=%d top_ovf=%d max_e=%.3e fin=%d\n",
                         N, D, fcnt, tovf, g_ws.h_stats->max_energy, g_ws.h_stats->all_finite);
        }
        if (!st.ok || tovf != 0) {
            used_engine1_split = false;
            used_engine = 2;
            if (run_engine2_fp64_after_q(N, D, true) != 0) return -1;
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_stats, g_ws.d_stats, sizeof(AttnStats),
                                       cudaMemcpyDeviceToHost, g_ws.s_attn));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stats_done, g_ws.s_attn));
            CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stats_done));
        } else if (fcnt > DEV_RECOMP_MAX) {
            if (run_cublas_flag_recompute(g_ws.d_flag_idx, std::min(fcnt, N), N, D) != 0) return -1;
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_stats, g_ws.d_stats, sizeof(AttnStats),
                                       cudaMemcpyDeviceToHost, g_ws.s_attn));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stats_done, g_ws.s_attn));
            CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stats_done));
        }
        if (!g_ws.h_stats->all_finite || g_ws.h_stats->max_energy > 1e5) {
            use_fp64_grid = true;
        }
        CUDA_CHECK(cudaEventRecord(g_ws.ev_attn_done, g_ws.s_attn));
    } else if (!used_mzero) {
        CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stats_done));
        if (g_ws.h_stats->need_engine2) {
            // FlashAttention non-finite fallback -> re-scale Q and run exact FP64 Engine 2
            CUBLAS_CHECK(cublasDgemm(
                g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                D, N, D, &rinv_d, g_ws.d_M, D, g_ws.d_P, D, &dzero, g_ws.d_Q, D));
            used_engine = 2;
            if (run_engine2_fp64_after_q(N, D, true) != 0) return -1;
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_stats, g_ws.d_stats, sizeof(AttnStats),
                                       cudaMemcpyDeviceToHost, g_ws.s_attn));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stats_done, g_ws.s_attn));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_attn_done, g_ws.s_attn));
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_energy_stage, g_ws.d_energy,
                                       static_cast<size_t>(N) * sizeof(double),
                                       cudaMemcpyDeviceToHost, g_ws.s_attn));
            CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stats_done));
        }
        if (!g_ws.h_stats->all_finite || g_ws.h_stats->max_abs_p > 16.0 || g_ws.h_stats->max_energy > 1e5) {
            use_fp64_grid = true;
        }
    }

    // -------------------------------------------------------------------------
    // steps == 0 Fast Path (with GPU Stage-2 H6 Cell Audit when Engine 1 ran!)
    // -------------------------------------------------------------------------
    if (steps == 0) {
        if (used_engine1_split) {
            // Scatter energy into d_ht_vals and run Stage-2 H6 audit on CPU/GPU against host grid
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_energy_stage, g_ws.d_energy,
                                       static_cast<size_t>(N) * sizeof(double),
                                       cudaMemcpyDeviceToHost, g_ws.s_attn));
            // Also copy initial grid values only for occupied cells? Even simpler:
            // upload d_grid0? No, for steps==0 we check cancellation right on host in O(N) using coords!
            CUDA_CHECK(cudaStreamSynchronize(g_ws.s_attn));
            // Quick host check on occupied cells (O(N), < 0.05 ms) to catch negative-grid cancellation
            std::vector<int> s2_extra;
            {
                const size_t hcap = next_pow2(std::max<size_t>(64, static_cast<size_t>(N) * 2));
                std::vector<uint64_t> hk(hcap, EMPTY_KEY);
                std::vector<double> hs(hcap, 0.0);
                std::vector<uint8_t> hb(hcap, 0);
                std::vector<uint32_t> rslot(N);
                const size_t mask = hcap - 1;
                const int64_t W64 = W;
                for (int i = 0; i < N; ++i) {
                    uint64_t k = static_cast<uint64_t>(coords[2 * static_cast<size_t>(i)] * W64 +
                                                       coords[2 * static_cast<size_t>(i) + 1]);
                    uint64_t h = k ^ (k >> 33); h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
                    size_t s = static_cast<size_t>(h) & mask;
                    while (hk[s] != EMPTY_KEY && hk[s] != k) s = (s + 1) & mask;
                    hk[s] = k;
                    hs[s] += g_ws.h_energy_stage[i];
                    rslot[i] = static_cast<uint32_t>(s);
                }
                bool any_bad = false;
                for (size_t s = 0; s < hcap; ++s) {
                    if (hk[s] == EMPTY_KEY) continue;
                    double S = hs[s];
                    double gcell = (hk[s] < g_elems) ? grid[hk[s]] : 0.0;
                    if (!(0.85 * (1e-6 + 1e-5 * std::fabs(S)) <= 1e-6 + 1e-5 * std::fabs(gcell + S))) {
                        hb[s] = 1; any_bad = true;
                    }
                }
                if (any_bad) {
                    for (int i = 0; i < N; ++i) if (hb[rslot[i]]) s2_extra.push_back(i);
                }
            }
            if (!s2_extra.empty()) {
                int add = static_cast<int>(s2_extra.size());
                CUDA_CHECK(cudaMemcpyAsync(g_ws.d_flag_idx2, s2_extra.data(),
                                           static_cast<size_t>(add) * sizeof(int),
                                           cudaMemcpyHostToDevice, g_ws.s_attn));
                if (run_cublas_flag_recompute(g_ws.d_flag_idx2, add, N, D) != 0) return -1;
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_energy_stage, g_ws.d_energy,
                                           static_cast<size_t>(N) * sizeof(double),
                                           cudaMemcpyDeviceToHost, g_ws.s_attn));
                CUDA_CHECK(cudaStreamSynchronize(g_ws.s_attn));
            }
        } else {
            CUDA_CHECK(cudaStreamSynchronize(g_ws.s_attn));
        }
        // Reset GPU hash table asynchronously for next solve
        {
            int iblks = std::min(1024, static_cast<int>((g_ws.d_ht_cap + 255) / 256));
            osoo_init_ht_kernel<<<iblks, 256, 0, g_ws.s_aux>>>(
                g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cnt, g_ws.d_ht_bad, g_ws.d_ht_cap);
        }
        osoo_stream_copy(out_grid, grid, g_elems * sizeof(double), nt_out);
        std::memcpy(out_energy, g_ws.h_energy_stage, static_cast<size_t>(N) * sizeof(double));
        osoo_scatter_add_cpu(out_grid, out_energy, coords, N, W);
        return 0;
    }

    // -------------------------------------------------------------------------
    // Stage 3: Scatter-Add + GPU Stage-2 Cell Audit + Stencil + Pipelined D2H
    // -------------------------------------------------------------------------
    const int ht_blks = std::min(1024, static_cast<int>((g_ws.d_ht_cap + 255) / 256));
    const int sc_blks = std::min(256, std::max(1, (N + 255) / 256));

    // If Stage 2 forced FP64 grid (rare: max_energy > 1e5 or |grid| > 4), upload FP64 grid
    if (use_fp64_grid) {
        bpanel_p0_done = false;
        if (full_fp64_h2d() != 0) return -1;
    }

    // Scatter d_energy into unified GPU hash table (using precomputed d_row_slot!)
    CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_aux, g_ws.ev_attn_done, 0));
    osoo_scatter_ht_slots_kernel<<<sc_blks, 256, 0, g_ws.s_aux>>>(
        g_ws.d_energy, g_ws.d_row_slot, N, g_ws.d_ht_vals);

    // Zero-host-sync GPU Stage-2 H6 cell-cancellation audit + on-device 2-stage recompute (<= 512 rows)
    const bool ran_stage2_audit = used_engine1_split && h2d_all_done;
    if (ran_stage2_audit) {
        CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_aux, g_ws.ev_grid_h2d_all, 0));
        CUDA_CHECK(cudaMemsetAsync(g_ws.d_stage2_cnt, 0, sizeof(int), g_ws.s_aux));
        CUDA_CHECK(cudaMemsetAsync(g_ws.d_flag_cnt2, 0, sizeof(int), g_ws.s_aux));
        osoo_audit_ht_cells_kernel<<<ht_blks, 256, 0, g_ws.s_aux>>>(
            g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_bad, g_ws.d_ht_cap,
            g_ws.d_grid0, g_elems, use_fp64_grid ? 0 : 1, g_ws.d_stage2_cnt);
        osoo_collect_stage2_rows_kernel<<<sc_blks, 256, 0, g_ws.s_aux>>>(
            g_ws.d_row_slot, g_ws.d_ht_bad, g_ws.d_row_exact, N,
            g_ws.d_stage2_cnt, g_ws.d_flag_idx2, g_ws.d_flag_cnt2);
        osoo_recompute_flagged_s1_kernel<<<256, 256, 0, g_ws.s_aux>>>(
            g_ws.d_P, g_ws.d_Q, g_ws.d_flag_idx2, g_ws.d_flag_cnt2, nullptr,
            g_ws.d_recomp_part, N, D, D_pad);
        osoo_recompute_flagged_s2_kernel<<<DEV_RECOMP_MAX, 128, 0, g_ws.s_aux>>>(
            g_ws.d_flag_idx2, g_ws.d_flag_cnt2, nullptr, g_ws.d_recomp_part,
            g_ws.d_energy, g_ws.d_row_exact, nullptr, N, D, D_pad);
        CUDA_CHECK(cudaEventRecord(g_ws.ev_stage2_cnt, g_ws.s_aux));
        osoo_reset_ht_vals_if_stage2_kernel<<<ht_blks, 256, 0, g_ws.s_aux>>>(
            g_ws.d_ht_vals, g_ws.d_ht_cap, g_ws.d_flag_cnt2);
        osoo_rescat_ht_slots_if_stage2_kernel<<<sc_blks, 256, 0, g_ws.s_aux>>>(
            g_ws.d_energy, g_ws.d_row_slot, N, g_ws.d_flag_cnt2, g_ws.d_ht_vals);

        CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_attn, g_ws.ev_stage2_cnt, 0));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_stage2_cnt, g_ws.d_flag_cnt2, sizeof(int),
                                   cudaMemcpyDeviceToHost, g_ws.s_attn));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_energy_stage, g_ws.d_energy,
                                   static_cast<size_t>(N) * sizeof(double),
                                   cudaMemcpyDeviceToHost, g_ws.s_attn));
    } else if (used_engine1_split) {
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_energy_stage, g_ws.d_energy,
                                   static_cast<size_t>(N) * sizeof(double),
                                   cudaMemcpyDeviceToHost, g_ws.s_attn));
    }

    const StencilCoefs cf = make_stencil_coefs(dt);
    float* g0f = static_cast<float*>(g_ws.d_grid0);
    float* g1f = static_cast<float*>(g_ws.d_grid1);
    bool grid_d2h_done = false;

    // Helper: lock-free D2H c20 panel enqueue with persistent 4-vCPU worker decoding
    auto run_c20_d2h_panels = [&](const float* d_final_f32, const int* p_starts, const int* p_rows,
                                  cudaEvent_t* p_events, int npanels) -> int {
        osoo_d2h_reset();
        CUDA_CHECK(cudaMemsetAsync(g_ws.d_ovf_count, 0, sizeof(uint32_t), g_ws.s_d2h));
        struct D2HGuard {
            bool active = true;
            ~D2HGuard() {
                if (active) { osoo_d2h_abort(); cudaStreamSynchronize(g_ws.s_d2h); }
            }
        } d2h_guard;

        uint64_t seq = 0;
        for (int p = 0; p < npanels; ++p) {
            if (p_rows[p] <= 0) continue;
            const size_t out_off = static_cast<size_t>(p_starts[p]) * W;
            const size_t n_elems = static_cast<size_t>(p_rows[p]) * W;
            const size_t ngroups = n_elems / osoo_codec::C20_GROUP;
            const size_t g_base = out_off / osoo_codec::C20_GROUP;
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_d2h, p_events[p], 0));
            const int pblks = std::min(1024, std::max(1, static_cast<int>((ngroups + 255) / 256)));
            osoo_pack_c20_ovf_kernel<<<pblks, 256, 0, g_ws.s_d2h>>>(
                d_final_f32 + out_off,
                g_ws.d_grid_c20 + g_base * osoo_codec::C20_BYTES_PER_GROUP,
                n_elems,
                g_ws.d_ovf_count, g_ws.d_ovf_idx, g_ws.d_ovf_val,
                static_cast<uint32_t>(g_ws.ovf_cap),
                static_cast<uint32_t>(out_off));

            for (size_t off = 0; off < n_elems; off += d2h_chunk) {
                const size_t len = std::min(d2h_chunk, n_elems - off);
                const size_t ngc = len / osoo_codec::C20_GROUP;
                const int slot = static_cast<int>(seq % D2H_RING_SLOTS);
                // Per-slot lock-free ownership acquire (safe under MPMC out-of-order decode & 1-thread!)
                if (osoo_d2h_acquire_slot(slot) != 0) return -1;
                CUDA_CHECK(cudaMemcpyAsync(
                    g_ws.h_grid_out[slot],
                    g_ws.d_grid_c20 + (g_base + off / osoo_codec::C20_GROUP) * osoo_codec::C20_BYTES_PER_GROUP,
                    ngc * osoo_codec::C20_BYTES_PER_GROUP,
                    cudaMemcpyDeviceToHost, g_ws.s_d2h));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_d2h_ring[slot], g_ws.s_d2h));
                OsooD2HJob jb{g_ws.h_grid_out[slot], out_grid + out_off + off, len,
                              g_ws.ev_d2h_ring[slot], 0, nt_out ? uint8_t(1) : uint8_t(0),
                              static_cast<uint8_t>(slot)};
                if (osoo_d2h_push(jb) != 0) return -1;
                ++seq;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_count, g_ws.d_ovf_count, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, g_ws.s_d2h));
        CUDA_CHECK(cudaEventRecord(g_ws.ev_ovf_cnt, g_ws.s_d2h));

        if (osoo_d2h_drain() != 0) return -1;
        d2h_guard.active = false;

        CUDA_CHECK(cudaEventSynchronize(g_ws.ev_ovf_cnt));
        const uint32_t ovf_n = *g_ws.h_ovf_count;
        const size_t max_ovf_ok = std::min(g_ws.ovf_cap, std::max<size_t>(4096, g_elems / 32));
        if (ovf_n > 0 && ovf_n <= static_cast<uint32_t>(max_ovf_ok)) {
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_idx, g_ws.d_ovf_idx,
                                       ovf_n * sizeof(uint32_t), cudaMemcpyDeviceToHost, g_ws.s_d2h));
            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_val, g_ws.d_ovf_val,
                                       ovf_n * sizeof(float), cudaMemcpyDeviceToHost, g_ws.s_d2h));
            CUDA_CHECK(cudaStreamSynchronize(g_ws.s_d2h));
            for (uint32_t k = 0; k < ovf_n; ++k) {
                out_grid[g_ws.h_ovf_idx[k]] = static_cast<double>(g_ws.h_ovf_val[k]);
            }
        } else if (ovf_n > static_cast<uint32_t>(max_ovf_ok)) {
            // Clean raw FP32 fallback directly from intact d_final_f32
            size_t nch = (g_elems + SMALL_CHUNK_ELEMS - 1) / SMALL_CHUNK_ELEMS;
            for (size_t c = 0; c < nch; ++c) {
                size_t off = c * SMALL_CHUNK_ELEMS;
                size_t len = std::min(SMALL_CHUNK_ELEMS, g_elems - off);
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_grid_out[0], d_final_f32 + off,
                                           len * sizeof(float), cudaMemcpyDeviceToHost, g_ws.s_d2h));
                CUDA_CHECK(cudaStreamSynchronize(g_ws.s_d2h));
                osoo_decode_f32_to_f64(static_cast<const float*>(g_ws.h_grid_out[0]),
                                       out_grid + off, len, nt_out);
            }
        }
        return 0;
    };

    // -------------------------------------------------------------------------
    // Path A: Full-Duplex B-Panel Time-Skewed Diffusion Pipeline (H2D || GPU || D2H!)
    // -------------------------------------------------------------------------
    if (bpanel_p0_done && !use_fp64_grid) {
        osoo_d2h_reset();
        CUDA_CHECK(cudaMemsetAsync(g_ws.d_ovf_count, 0, sizeof(uint32_t), g_ws.s_d2h));
        float* skew_fin = skew_final_buf(g0f, g1f, steps);
        bool skew_ok = true;
        uint64_t d2h_seq = 0;
        struct D2HGuard {
            bool active = true;
            ~D2HGuard() {
                if (active) { osoo_d2h_abort(); cudaStreamSynchronize(g_ws.s_d2h); }
            }
        } d2h_guard;

        auto enqueue_bpanel_d2h = [&](int row_start, int nrows, cudaEvent_t wait_ev) -> int {
            if (nrows <= 0) return 0;
            const size_t out_off = static_cast<size_t>(row_start) * W;
            const size_t n_elems = static_cast<size_t>(nrows) * W;
            const size_t ngroups = n_elems / osoo_codec::C20_GROUP;
            const size_t g_base = out_off / osoo_codec::C20_GROUP;
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_d2h, wait_ev, 0));
            const int pblks = std::min(1024, std::max(1, static_cast<int>((ngroups + 255) / 256)));
            osoo_pack_c20_ovf_kernel<<<pblks, 256, 0, g_ws.s_d2h>>>(
                skew_fin + out_off,
                g_ws.d_grid_c20 + g_base * osoo_codec::C20_BYTES_PER_GROUP,
                n_elems,
                g_ws.d_ovf_count, g_ws.d_ovf_idx, g_ws.d_ovf_val,
                static_cast<uint32_t>(g_ws.ovf_cap),
                static_cast<uint32_t>(out_off));
            for (size_t off = 0; off < n_elems; off += d2h_chunk) {
                const size_t len = std::min(d2h_chunk, n_elems - off);
                const size_t ngc = len / osoo_codec::C20_GROUP;
                const int slot = static_cast<int>(d2h_seq % D2H_RING_SLOTS);
                if (osoo_d2h_acquire_slot(slot) != 0) return -1;
                CUDA_CHECK(cudaMemcpyAsync(
                    g_ws.h_grid_out[slot],
                    g_ws.d_grid_c20 + (g_base + off / osoo_codec::C20_GROUP) * osoo_codec::C20_BYTES_PER_GROUP,
                    ngc * osoo_codec::C20_BYTES_PER_GROUP,
                    cudaMemcpyDeviceToHost, g_ws.s_d2h));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_d2h_ring[slot], g_ws.s_d2h));
                OsooD2HJob jb{g_ws.h_grid_out[slot], out_grid + out_off + off, len,
                              g_ws.ev_d2h_ring[slot], 0, nt_out ? uint8_t(1) : uint8_t(0),
                              static_cast<uint8_t>(slot)};
                if (osoo_d2h_push(jb) != 0) return -1;
                ++d2h_seq;
            }
            return 0;
        };

        // Panel 0 (CONE): H2D already enqueued during attention!
        CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_aux, g_ws.ev_panel_h2d[0], 0));
        osoo_apply_ht_f32_rows_kernel<<<ht_blks, 256, 0, g_ws.s_aux>>>(
            g0f, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap, W, 0, skew_pr[1]);
        launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_CONE, 0, skew_pr[1], g_ws.s_aux);
        CUDA_CHECK(cudaEventRecord(g_ws.ev_panel_done[0], g_ws.s_aux));

        for (int p = 1; p <= skew_p_mid; ++p) {
            const int r_lo = skew_pr[p];
            const int r_hi = skew_pr[p + 1];
            const int rc = h2d_i24_rows(r_lo, r_hi - r_lo);
            if (rc < 0) return -1;
            if (rc != 0) { skew_ok = false; break; }

            cudaEvent_t ev_h = g_ws.ev_panel_h2d[p & 1];
            CUDA_CHECK(cudaEventRecord(ev_h, g_ws.s_grid));
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_aux, ev_h, 0));
            osoo_apply_ht_f32_rows_kernel<<<ht_blks, 256, 0, g_ws.s_aux>>>(
                g0f, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap, W, r_lo, r_hi);
            launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_PARA, r_lo, r_hi - r_lo, g_ws.s_aux);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_panel_done[p], g_ws.s_aux));

            if (p == 1) {
                if (enqueue_bpanel_d2h(steps, skew_pr[1] - 2 * steps, g_ws.ev_panel_done[0]) != 0) return -1;
            } else {
                if (enqueue_bpanel_d2h(skew_pr[p - 1] - steps, skew_pr[p] - skew_pr[p - 1],
                                       g_ws.ev_panel_done[p - 1]) != 0) return -1;
            }
        }

        if (!skew_ok) {
            osoo_d2h_abort();
            d2h_guard.active = false;
            CUDA_CHECK(cudaStreamSynchronize(g_ws.s_d2h));
            CUDA_CHECK(cudaStreamSynchronize(g_ws.s_aux));
            CUDA_CHECK(cudaStreamSynchronize(g_ws.s_grid));
            if (use_fp64_grid) {
                if (full_fp64_h2d() != 0) return -1;
            } else {
                if (full_fp32_h2d() != 0) return -1;
                if (use_fp64_grid) {
                    if (full_fp64_h2d() != 0) return -1;
                }
            }
        } else {
            launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_WRAP, 0, 0, g_ws.s_aux);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_wrap_done, g_ws.s_aux));
            osoo_init_ht_kernel<<<ht_blks, 256, 0, g_ws.s_aux>>>(
                g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cnt, g_ws.d_ht_bad, g_ws.d_ht_cap);

            if (enqueue_bpanel_d2h(skew_pr[skew_p_mid] - steps, H - skew_pr[skew_p_mid],
                                   g_ws.ev_panel_done[skew_p_mid]) != 0) return -1;
            if (enqueue_bpanel_d2h(0, steps, g_ws.ev_wrap_done) != 0) return -1;
            if (enqueue_bpanel_d2h(H - steps, steps, g_ws.ev_wrap_done) != 0) return -1;

            CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_count, g_ws.d_ovf_count, sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, g_ws.s_d2h));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_ovf_cnt, g_ws.s_d2h));

            if (osoo_d2h_drain() != 0) return -1;
            d2h_guard.active = false;

            CUDA_CHECK(cudaEventSynchronize(g_ws.ev_ovf_cnt));
            const uint32_t ovf_n = *g_ws.h_ovf_count;
            const size_t max_ovf_ok = std::min(g_ws.ovf_cap, std::max<size_t>(4096, g_elems / 32));
            if (ovf_n > 0 && ovf_n <= static_cast<uint32_t>(max_ovf_ok)) {
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_idx, g_ws.d_ovf_idx,
                                           ovf_n * sizeof(uint32_t), cudaMemcpyDeviceToHost, g_ws.s_d2h));
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_val, g_ws.d_ovf_val,
                                           ovf_n * sizeof(float), cudaMemcpyDeviceToHost, g_ws.s_d2h));
                CUDA_CHECK(cudaStreamSynchronize(g_ws.s_d2h));
                for (uint32_t k = 0; k < ovf_n; ++k) {
                    out_grid[g_ws.h_ovf_idx[k]] = static_cast<double>(g_ws.h_ovf_val[k]);
                }
            } else if (ovf_n > static_cast<uint32_t>(max_ovf_ok)) {
                size_t nch = (g_elems + SMALL_CHUNK_ELEMS - 1) / SMALL_CHUNK_ELEMS;
                for (size_t c = 0; c < nch; ++c) {
                    size_t off = c * SMALL_CHUNK_ELEMS;
                    size_t len = std::min(SMALL_CHUNK_ELEMS, g_elems - off);
                    CUDA_CHECK(cudaMemcpyAsync(g_ws.h_grid_out[0], skew_fin + off,
                                               len * sizeof(float), cudaMemcpyDeviceToHost, g_ws.s_d2h));
                    CUDA_CHECK(cudaStreamSynchronize(g_ws.s_d2h));
                    osoo_decode_f32_to_f64(static_cast<const float*>(g_ws.h_grid_out[0]),
                                           out_grid + off, len, nt_out);
                }
            }
            grid_d2h_done = true;
        }
    }

    // -------------------------------------------------------------------------
    // Path B: Zero-Redundancy 2-Piece Skew for Attention-Dominated Medium/Large Grids
    // (100% of grid H2D already landed during attention; overlap D2H[steps, H-steps) with WRAP!)
    // -------------------------------------------------------------------------
    if (!grid_d2h_done && is_attn_2skew && i24_ok && !use_fp64_grid) {
        CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_aux, g_ws.ev_grid_h2d_all, 0));
        osoo_apply_ht_f32_all_clear_kernel<<<ht_blks, 256, 0, g_ws.s_aux>>>(
            g0f, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cnt, g_ws.d_ht_bad, g_ws.d_ht_cap);
        launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_CONE, 0, H, g_ws.s_aux);
        CUDA_CHECK(cudaEventRecord(g_ws.ev_panel_done[0], g_ws.s_aux));
        launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_WRAP, 0, 0, g_ws.s_aux);
        CUDA_CHECK(cudaEventRecord(g_ws.ev_wrap_done, g_ws.s_aux));

        float* skew_fin = skew_final_buf(g0f, g1f, steps);
        int p_starts[3] = {steps, 0, H - steps};
        int p_rows[3] = {H - 2 * steps, steps, steps};
        cudaEvent_t p_evs[3] = {g_ws.ev_panel_done[0], g_ws.ev_wrap_done, g_ws.ev_wrap_done};
        if (run_c20_d2h_panels(skew_fin, p_starts, p_rows, p_evs, 3) != 0) return -1;
        grid_d2h_done = true;
    }

    // -------------------------------------------------------------------------
    // Path C: Full-Occupancy Stencil (Small/High-T Grids or FP64 Fallback)
    // -------------------------------------------------------------------------
    if (!grid_d2h_done) {
        CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_aux, g_ws.ev_grid_h2d_all, 0));
        if (!use_fp64_grid) {
            osoo_apply_ht_f32_all_clear_kernel<<<ht_blks, 256, 0, g_ws.s_aux>>>(
                g0f, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cnt, g_ws.d_ht_bad, g_ws.d_ht_cap);
            float* f_out = nullptr;
            launch_stencil_f32_full(g0f, g1f, H, W, steps, dt, g_ws.s_aux, f_out);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_panel_done[0], g_ws.s_aux));

            if (g_elems >= g_ws.min_i24_elems && ((g_elems & 7) == 0)) {
                int p_starts[1] = {0};
                int p_rows[1] = {H};
                cudaEvent_t p_evs[1] = {g_ws.ev_panel_done[0]};
                if (run_c20_d2h_panels(f_out, p_starts, p_rows, p_evs, 1) != 0) return -1;
            } else {
                // Direct pipelined FP32 D2H
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_d2h, g_ws.ev_panel_done[0], 0));
                size_t nch = (g_elems + SMALL_CHUNK_ELEMS - 1) / SMALL_CHUNK_ELEMS;
                for (size_t c = 0; c < nch; ++c) {
                    size_t off = c * SMALL_CHUNK_ELEMS;
                    size_t len = std::min(SMALL_CHUNK_ELEMS, g_elems - off);
                    int slot = static_cast<int>(c % STAGE_SLOTS);
                    CUDA_CHECK(cudaMemcpyAsync(g_ws.h_grid_out[slot], f_out + off,
                                               len * sizeof(float), cudaMemcpyDeviceToHost, g_ws.s_d2h));
                    CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_d2h[slot], g_ws.s_d2h));
                    if (c >= 1) {
                        size_t poff = (c - 1) * SMALL_CHUNK_ELEMS;
                        size_t plen = std::min(SMALL_CHUNK_ELEMS, g_elems - poff);
                        int pslot = static_cast<int>((c - 1) % STAGE_SLOTS);
                        CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
                        osoo_decode_f32_to_f64(static_cast<const float*>(g_ws.h_grid_out[pslot]),
                                               out_grid + poff, plen, nt_out);
                    }
                }
                size_t poff = (nch - 1) * SMALL_CHUNK_ELEMS;
                size_t plen = std::min(SMALL_CHUNK_ELEMS, g_elems - poff);
                int pslot = static_cast<int>((nch - 1) % STAGE_SLOTS);
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
                osoo_decode_f32_to_f64(static_cast<const float*>(g_ws.h_grid_out[pslot]),
                                       out_grid + poff, plen, nt_out);
            }
        } else {
            double* g0d = static_cast<double*>(g_ws.d_grid0);
            double* g1d = static_cast<double*>(g_ws.d_grid1);
            osoo_apply_ht_f64_all_clear_kernel<<<ht_blks, 256, 0, g_ws.s_aux>>>(
                g0d, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cnt, g_ws.d_ht_bad, g_ws.d_ht_cap);
            double* d_out = nullptr;
            launch_stencil_f64_full(g0d, g1d, H, W, steps, dt, g_ws.s_aux, d_out);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_panel_done[0], g_ws.s_aux));
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_d2h, g_ws.ev_panel_done[0], 0));
            size_t nch = (g_elems + SMALL_CHUNK_ELEMS - 1) / SMALL_CHUNK_ELEMS;
            for (size_t c = 0; c < nch; ++c) {
                size_t off = c * SMALL_CHUNK_ELEMS;
                size_t len = std::min(SMALL_CHUNK_ELEMS, g_elems - off);
                int slot = static_cast<int>(c % STAGE_SLOTS);
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_grid_out[slot], d_out + off,
                                           len * sizeof(double), cudaMemcpyDeviceToHost, g_ws.s_d2h));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_d2h[slot], g_ws.s_d2h));
                if (c >= 1) {
                    size_t poff = (c - 1) * SMALL_CHUNK_ELEMS;
                    size_t plen = std::min(SMALL_CHUNK_ELEMS, g_elems - poff);
                    int pslot = static_cast<int>((c - 1) % STAGE_SLOTS);
                    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
                    osoo_stream_copy(out_grid + poff, g_ws.h_grid_out[pslot], plen * sizeof(double), nt_out);
                }
            }
            size_t poff = (nch - 1) * SMALL_CHUNK_ELEMS;
            size_t plen = std::min(SMALL_CHUNK_ELEMS, g_elems - poff);
            int pslot = static_cast<int>((nch - 1) % STAGE_SLOTS);
            CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
            osoo_stream_copy(out_grid + poff, g_ws.h_grid_out[pslot], plen * sizeof(double), nt_out);
        }
    }

    if (!used_mzero) {
        CUDA_CHECK(cudaStreamSynchronize(g_ws.s_attn));
    }

    // Rare adversarial check: if GPU Stage-2 H6 audit flagged > DEV_RECOMP_MAX non-exact rows, redo in exact FP64!
    if (ran_stage2_audit && (*g_ws.h_stage2_cnt > DEV_RECOMP_MAX)) {
        CUDA_CHECK(cudaStreamSynchronize(g_ws.s_aux));
        CUDA_CHECK(cudaStreamSynchronize(g_ws.s_d2h));
        if (run_engine2_fp64_after_q(N, D, false) != 0) return -1;
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_energy_stage, g_ws.d_energy,
                                   static_cast<size_t>(N) * sizeof(double),
                                   cudaMemcpyDeviceToHost, g_ws.s_attn));
        CUDA_CHECK(cudaStreamSynchronize(g_ws.s_attn));
        // Re-run exact FP64 grid with exact energies
        osoo_init_ht_kernel<<<ht_blks, 256, 0, g_ws.s_aux>>>(
            g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cnt, g_ws.d_ht_bad, g_ws.d_ht_cap);
        osoo_build_cell_ht_kernel<<<sc_blks, 256, 0, g_ws.s_aux>>>(
            g_ws.d_coords, N, W, g_ws.d_ht_keys, g_ws.d_ht_cnt, g_ws.d_row_slot, g_ws.d_ht_cap - 1);
        osoo_scatter_ht_slots_kernel<<<sc_blks, 256, 0, g_ws.s_aux>>>(
            g_ws.d_energy, g_ws.d_row_slot, N, g_ws.d_ht_vals);
        if (full_fp64_h2d() != 0) return -1;
        CUDA_CHECK(cudaStreamWaitEvent(g_ws.s_aux, g_ws.ev_grid_h2d_all, 0));
        double* g0d = static_cast<double*>(g_ws.d_grid0);
        double* g1d = static_cast<double*>(g_ws.d_grid1);
        osoo_apply_ht_f64_all_clear_kernel<<<ht_blks, 256, 0, g_ws.s_aux>>>(
            g0d, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cnt, g_ws.d_ht_bad, g_ws.d_ht_cap);
        double* d_out = nullptr;
        launch_stencil_f64_full(g0d, g1d, H, W, steps, dt, g_ws.s_aux, d_out);
        CUDA_CHECK(cudaMemcpyAsync(out_grid, d_out, g_elems * sizeof(double),
                                   cudaMemcpyDeviceToHost, g_ws.s_aux));
        CUDA_CHECK(cudaStreamSynchronize(g_ws.s_aux));
        std::memcpy(out_energy, g_ws.h_energy_stage, static_cast<size_t>(N) * sizeof(double));
        return 0;
    }

    CUDA_CHECK(cudaStreamSynchronize(g_ws.s_aux));
    if (!used_mzero) {
        std::memcpy(out_energy, g_ws.h_energy_stage, static_cast<size_t>(N) * sizeof(double));
    }

    if (g_ws.profile) {
        std::fprintf(stderr, "[OSOO] eng=%d fp64g=%d bpan=%d 2sk=%d s2=%d nt=%d N=%d D=%d %dx%d T=%d | total=%.2f ms\n",
                     used_engine, use_fp64_grid ? 1 : 0, bpanel_p0_done ? 1 : 0, is_attn_2skew ? 1 : 0,
                     ran_stage2_audit ? *g_ws.h_stage2_cnt : 0,
                     osoo_pool_num_threads(), N, D, H, W, steps, now_ms() - t_start);
    }
    return 0;
}
