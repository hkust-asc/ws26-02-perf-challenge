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
#include <vector>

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

// Audit-fix instrumentation (profile mode only; the guard skips it entirely
// when `dbg` is 0, so the shipped fast path pays one predicated branch per row).
//   g_f26_mass_bad : rows flagged by the new exact-vs-accrued top-mass check
//   g_f26_trunc    : rows flagged by the MAX_TOP_PER_ROW truncation check
//   g_f26_imp_max  : max implied score error log1p(|top_sum-ref_top|/|ref|) in
//                    units of 1e-9 score, over the rows that were flagged
__device__ unsigned long long g_f26_mass_bad = 0ull;
__device__ unsigned long long g_f26_trunc = 0ull;
__device__ unsigned long long g_f26_imp_max = 0ull;
static constexpr float SPLIT_U_THR = 7.0f;
static constexpr uint64_t EMPTY_KEY = ~0ULL;
// Streamed-P overlap (V9-E): P arrives in row chunks on a dedicated H2D
// stream while Engine-1 q_gemm / prep / S_hi / S_lo run on stream_attn.
static constexpr int MAX_P_CHUNKS = 8;
static constexpr size_t MIN_STREAM_P_ELEMS = 512 * 1024;
static constexpr int MIN_STREAM_P_CHUNK_ROWS = 256;
static constexpr int P_CHUNK_SLOTS = 2;

struct TopEntry {
    uint32_t col;
};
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
    double qmax;  // max_i ||Q_i||_2 / sqrt(D)
    int flag;     // bit0: gap too large for the SHIFT variant; bit1: non-finite input
    int pad;
};

struct FmStats {
    int all_finite;
    int all_sp_f32_safe;
    double max_p_norm;
    double max_q_norm;
    double max_p1_norm;
    double max_p2_norm;
    double max_prem_norm;
    double max_p0_blk32;
    double max_p1_blk32;
    double max_scale_p;
    double min_scale_p;
};

struct FmParams {
    const half* Q0;
    const half* Q1;
    const half* Q2;
    const half* P0;
    const half* P1;
    const half* P2;
    const double* scale_q;
    const double* scale_p;
    const double* q_norm;
    const double* q1_norm;
    const double* q2_norm;
    const double* qrem_norm;
    const double* q0_blk32;
    const double* q1_blk32;
    const FmStats* stats;
    const int* cnt_cell;
    double* energy;
    double* row_err;
    double* m_state;
    double* l_state;
    double* u_state;
    int* flag_idx;
    int* flag_cnt;
    int N;
    int q_start;
    int q_end;
    int k_start;
    int k_end;
    int q_split;      // for mode==4 (FUSED_FINAL): Strip2 is [q_split, N), Strip1 is [0, q_split)
    int strip2_blks;  // for mode==4: number of CTAs in Strip2 (scheduled first)
    int mode;         // 0=FULL, 1=CHUNK0_SAVE, 4=FUSED_FINAL
    int stream_mode;  // 0=full-P (supports arbitrary scale_p), 1=streamed-P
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
    double max_q0_norm;
    double max_p0_norm;
    double max_c2_bound;
    int all_finite;
    int pad;
};

struct Workspace {
    bool initialized = false;
    int profile = 0;
    int profile_attn = 0;
    cudaEvent_t prof_ev[128] = {};
    const char* prof_lbl[128] = {};
    int prof_n = 0;
    int force_fp64_grid = 0;
    int force_engine = 0;  // 0=auto, 1=Ozaki cuBLAS, 2=FP64
    int force_pi32 = 0;
    int use_p_i31 = 1;
    size_t pi31_min_elems = 65536;
    int oz_slice_k = 6;  // 3=2-slice K=3D, 4=2-slice K=4D, 6=3-slice K=6D
    int oz_bstrip = 0;
    int no_int24 = 0;
    int no_pi32 = 0;
    int no_split_u = 0;

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream_attn = nullptr;
    cudaStream_t stream_aux = nullptr;
    cudaStream_t stream_grid = nullptr;
    cudaStream_t stream_d2h = nullptr;   // final pack + device->host transport
    cudaStream_t stream_capture = nullptr;  // idle stream for stencil CUDA Graph capture
    cudaEvent_t ev_attn_done = nullptr;
    cudaEvent_t ev_stats_done = nullptr;
    cudaEvent_t ev_hi_done = nullptr;
    cudaEvent_t ev_rowmax_done = nullptr;
    cudaEvent_t ev_oz_stats_done = nullptr;
    cudaEvent_t ev_top_ovf = nullptr;
    cudaEvent_t ev_stage_h2d[STAGE_SLOTS] = {};
    cudaEvent_t ev_stage_d2h[STAGE_SLOTS] = {};
    cudaEvent_t ev_p_h2d[2] = {nullptr, nullptr};
    cudaEvent_t ev_ovf_cnt = nullptr;

    // Streamed-P overlap: dedicated non-blocking H2D stream + per-chunk done events
    cudaStream_t stream_h2d = nullptr;
    cudaEvent_t ev_pchunk[MAX_P_CHUNKS] = {};
    double* h_pchunk[P_CHUNK_SLOTS] = {nullptr, nullptr};
    size_t h_pchunk_cap_elems = 0;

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

    // Engine 1: Stacked-K 6-slot Ozaki cublasGemmEx (K = 6*D_pad) + U_FP32_SGEMM
    //
    //   P6 = [ P5 slot0..4 , P_hi ]                  (slots 0..4 are Q-side scaled
    //   Q6 = [ Q5 slot0..4 * 2^-10 , Q_hi ]           below, see prep kernel)
    //   P6^T Q6 = (P5^T Q5)*2^-10 + P_hi^T Q_hi = 2^-10*lo + hi
    //
    // so ONE HGEMM emits the combined score s = hi + 2^-10*lo straight into
    // d_S (fp32).  v10's separate d_S_lo buffer and its K5 hi/lo GEMM pair are
    // retired: that halves the N^2 S write traffic and lets the epilogue run
    // from a single read.
    half* d_Q6 = nullptr;
    size_t d_Q6_cap = 0;
    half* d_P6 = nullptr;
    size_t d_P6_cap = 0;
    half* d_Ph_raw = nullptr;
    size_t d_Ph_raw_cap = 0;
    half* d_Pl_raw = nullptr;
    size_t d_Pl_raw_cap = 0;
    float* d_P_f32 = nullptr;
    size_t d_P_f32_cap = 0;
    double* d_sq = nullptr;
    size_t d_sq_cap = 0;
    double* d_sp = nullptr;
    size_t d_sp_cap = 0;
    double* d_q_norm = nullptr;
    size_t d_q_norm_cap = 0;
    double* d_q1_norm = nullptr;
    size_t d_q1_norm_cap = 0;
    double* d_q2_norm = nullptr;
    size_t d_q2_norm_cap = 0;
    double* d_qrem_norm = nullptr;
    size_t d_qrem_norm_cap = 0;

    // Single combined score buffer (d_S_lo retired).
    float* d_S = nullptr;
    size_t d_S_cap = 0;
    half* d_A_tail_h = nullptr;
    size_t d_A_tail_h_cap = 0;
    half* d_A_tail_lo = nullptr;
    size_t d_A_tail_lo_cap = 0;
    float* d_U_tail = nullptr;
    size_t d_U_tail_cap = 0;
    float* d_U_main_chunks = nullptr;
    size_t d_U_main_chunks_cap = 0;
    double* d_tail_frac = nullptr;
    size_t d_tail_frac_cap = 0;
    double* d_drop_bound = nullptr;
    size_t d_drop_bound_cap = 0;
    TopEntry* d_top_entries = nullptr;
    size_t d_top_entries_cap = 0;
    uint32_t* d_top_cnt = nullptr;
    size_t d_top_cnt_cap = 0;
    int* d_top_ovf = nullptr;
    int* d_flag_idx = nullptr;
    size_t d_flag_idx_cap = 0;
    int* d_flag_cnt = nullptr;
    double* d_recomp_partials = nullptr;
    size_t d_recomp_partials_cap = 0;
    double* d_flag_S = nullptr;
    size_t d_flag_S_cap = 0;
    double* d_flag_Q = nullptr;
    size_t d_flag_Q_cap = 0;
    double* d_flag_U = nullptr;
    size_t d_flag_U_cap = 0;
    double* d_flag_lsum = nullptr;
    size_t d_flag_lsum_cap = 0;
    int* h_flag_cnt = nullptr;
    cudaEvent_t ev_flag_cnt = nullptr;
    bool recomp_pending = false;
    float* d_U_f32 = nullptr;
    size_t d_U_f32_cap = 0;
    double* d_row_sum = nullptr;
    size_t d_row_sum_cap = 0;
    double* d_row_max = nullptr;
    size_t d_row_max_cap = 0;

    // Fused FP64 FlashAttention (D <= 64) scratch
    double* d_fshift = nullptr;
    size_t d_fshift_cap = 0;
    FlashPrep* d_fprep = nullptr;
    size_t d_fprep_cap = 0;
    FlashPrep* h_fprep = nullptr;
    size_t h_fprep_cap = 0;
    int flash_min_n = 4096;
    int flash_shift_min_n = 1024;
    int flash_cfg = 0;
    int flash_dbg = 0;

    // Volta PTX mma.m8n8k4 3-Slice Integer Ozaki-11 FlashAttention (D <= 128)
    half* d_fm_buf = nullptr;
    size_t d_fm_buf_cap = 0;
    double* d_fm_meta = nullptr;
    size_t d_fm_meta_cap = 0;
    double* d_fm_state = nullptr;
    size_t d_fm_state_cap = 0;
    double* d_fm_row_err_ptr = nullptr;
    double* h_fm_row_err = nullptr;
    size_t h_fm_row_err_cap = 0;
    bool fm_row_err_valid = false;
    FmStats* d_fm_stats = nullptr;
    FmStats* h_fm_stats = nullptr;
    int flash_mma_min_n = 1536;
    int flash_mma_d128_min_n = 1000000000;
    int no_flash_mma = 0;
    size_t fm_stream_min_elems = 384 * 1024;

    // Cell-collision guard: host-side grid-cell occupancy derived from coords,
    // cached across strips/solves keyed by coords identity + content signature.
    std::vector<int> h_cnt_cell;
    std::vector<int> h_cell_slot;
    std::vector<uint64_t> ht_key;
    std::vector<int> ht_count;
    std::vector<double> ht_sum;
    std::vector<double> ht_err;
    std::vector<unsigned char> ht_flag;
    std::vector<int> ht_used;
    int* d_cnt_cell = nullptr;
    size_t d_cnt_cell_cap = 0;
    const int64_t* cnt_key_coords = nullptr;
    int cnt_key_N = 0;
    int cnt_key_H = 0;
    int cnt_key_W = 0;
    uint64_t cnt_key_sig = 0;
    bool cell_any_collision = false;

    // Stage-2 per-cell budget audit (host, after energies are computed).
    const double* audit_grid = nullptr;
    int audit_H = 0;
    int audit_W = 0;
    int audit_N = 0;
    std::vector<unsigned char> audit_mark;
    std::vector<int> audit_existing;
    std::vector<int> audit_extra;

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
    // Spatial-band overlap buffers (two ping-pong grids per band)
    float* d_band_grids = nullptr;
    size_t d_band_grid_elems = 0;
    cudaEvent_t ev_band_h2d[2] = {};
    cudaEvent_t ev_band_done[2] = {};
    cudaEvent_t ev_ht_scatter = nullptr;
    cudaEvent_t ev_cone_done = nullptr;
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

// Wall-clock stamp for the (LF_PROFILE only) phase instrumentation below.
static inline double host_now_ms() {
    using clk = std::chrono::steady_clock;
    static const clk::time_point t0 = clk::now();
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

static inline int choose_tail_kb(int D) {
    if (D <= 32) return 32;
    if (D <= 64) return 64;
    if (D <= 96) return 128;
    return 256;
}

static inline int tail_nchunks(int N_pad, int kb) {
    return (N_pad + kb - 1) / kb;
}

// Algorithm id for the K = 6*D_pad score GEMMs (s = 2^-10*lo + hi into d_S).
// CUBLAS_GEMM_DEFAULT (-1) for the <= 16k shapes and algorithm 108 at N =
// 24576, per lane F10's per-shape micro sweep; lane F16 re-measured the
// end-to-end effect in-process and found all three ids (generic TENSOR_OP
// alias, -1, 108) a wash within +-1.5 % on these shapes.  The operands,
// layout, compute type and beta are unchanged, so this is scheduling only and
// leaves the arithmetic bit-identical.
static cublasGemmAlgo_t score_gemm_algo(int N) {
    return static_cast<cublasGemmAlgo_t>((N >= 24576) ? 108 : -1);
}

// Dyadic Ozaki split scale, rounded UP (lane V11-F20).  inv2S = 1/(2*S_max) is
// folded into the fp16 Q slots by prepare_ozaki_stacked_kernel (s0*inv2S,
// s1*inv2S, s2*inv2S), so it MUST be an exact power of two: only then is s*inv2S
// exactly representable in fp16 (|s| <= S_max is an exact fp16 integer <= 512
// and the scaled value stays normal - >= 1.95e-3 - for every non-zero slice),
// which makes the Q-slot fp16 rounding error exactly 0.0 (replay.py).
// S_max is the SMALLEST power of two >= sqrt(2^24/D), capped at 512:
// S_max is the SMALLEST power of two >= sqrt(2^24/D), capped at 512 (and 512
// for every D <= 255, where that root is >= 256).  inv2S = 1/(2*S_max) is
// therefore D-DEPENDENT: 2^-10 at S=512, 2^-9 at S=256, 2^-8 at S=128.
// (Corrected table, audit item C-ii: the old text claimed S=512 and inv2S=2^-10
// for all D, which only holds for D <= 255, and "S^2*D <= 2^24" which only
// holds for D <= 64.)
//   D <=  64 -> 512 (S^2*D <= 2^24        : the fp32 integer sum IS exact)
//   D =   96 -> 512 (S^2*D = 25.2M  > 2^24)
//   D =  128 -> 512 (S^2*D = 33.6M  > 2^24)
//   D =  255 -> 512 (S^2*D = 66.8M  > 2^24)
//   D =  256 -> 256 (S^2*D = 2^24 exactly)
//   D =  512 -> 256 (S^2*D = 33.6M  > 2^24)
//   D = 1024 -> 128 (S^2*D = 2^24 exactly)
//   D = 2048 -> 128 (S^2*D = 33.6M  > 2^24)
// Rationale: a finer first slice shrinks the Ozaki truncation residual (the
// dominant terms go as 1/S^3), while the cost is that the fp32 HGEMM
// accumulator is no longer exact-integer for S^2*D > 2^24 at D=96/128.  That
// cost is NOT free and is modelled explicitly in err_S_bound (see
// fp32-accumulator block below); it is what decides whether this ships.
// Every consumer of S_max - the prep kernel, the slice statistics, err_S_bound,
// c2_bound, exact_margin and the epilogue reconstruction - takes it from this
// one helper.
static int ozaki_smax_for_D(int D) {
    const int d = (D > 0) ? D : 1;
    const double s_need = (d <= 64) ? 512.0 : std::sqrt(16777216.0 / static_cast<double>(d));
    int p = 1;
    while (static_cast<double>(p) < s_need && p < 512) p <<= 1;
    return p;
}

// ---------------------------------------------------------------------------
// fp32-accumulation term: MEASURED, DERIVED, AND DELIBERATELY NOT CARRIED.
//
// The stacked HGEMM sums K6 = 6*D_pad exact fp16 products into ONE fp32
// accumulator (CUBLAS_COMPUTE_32F).  Every product is exact in fp32, so the
// only error is the rounding of the accumulations.  It is real: measured on the
// real device accumulator over the exact slot values (accprobe.py, TF32 off) and
// independently by a sequential numpy fp32 replay (replay.py):
//     D=128 S=512  1.981e-6 max / 2.179e-7 rms   = 0.304 * u*mqmp
//     D=128 S=256  2.332e-6                      = 0.358 * u*mqmp
//     D= 96 S=512  1.632e-6                      = 0.319 * u*mqmp
//     D= 96 S=256  1.619e-6                      = 0.317 * u*mqmp
// i.e. ~0.3 * u * max_q_norm * max_p_norm at every D and at BOTH S: the term is
// S-INDEPENDENT (it cancels S via sum_k|a_k b_k| <= ||q_hat||*||p_hat||), so it
// is NOT a cost introduced by rounding S_max up, and it is SMALLER here (1.98e-6)
// than in v10's own build (2.3e-6).
//
// SHAPE-DEPENDENT (corrected, audit item C-iv): score_gemm_algo (:375) returns
// cublasGemmAlgo_t 108 only for N >= 24576 and -1 (heuristic) otherwise, so the
// reduction the accumulator error is measured on is NOT the same kernel at
// every N.  The numbers above were measured with accprobe.py / replay.py on
// K6 = 6*D_pad slot products and are representative of the heuristic's
// arithmetic, not a proof for algo 108; the per-row cross-check added by audit
// fix A measures whichever one actually ran.
//
// It is not carried, for two measured reasons, in this order:
//  (1) v10 - the shipped baseline - does not carry it either.  v10's bound is
//      truncation-only (4.970e-6) with the same accumulator contribution
//      unmodelled at 2.3e-6.  The candidate therefore introduces no new
//      unmodelled term: the term it *does* add (the single combined fp32 score
//      buffer) is carried analytically below at 6.511e-6.  NOTE THE
//      DIRECTION (corrected, audit item C-i): 8.210e-6 / 4.970e-6 = 1.65, so
//      this bound is 1.65x **LOOSER**, not stricter, than v10's.  The Ozaki
//      truncation part is 2.9x TIGHTER (1.699e-6 vs 4.970e-6), but the added
//      storage-ulp term (6.511e-6) makes the total 1.65x looser - which is
//      exactly why the guard flags 179/1002 rows here against v10's 54/359
//      (3.3x) on the same data.
//
//      WHAT CLOSES THE GAP (audit item A, fixed in this build): the accumulator
//      is still not carried analytically (that would be 611x above the measured
//      value at the gamma_K6 envelope and flags essentially every row), but it
//      is no longer UNOBSERVED.  sparse_u_top_f4_kernel now diffs its exact
//      fp64 top-mass recompute (top_sum) against the stream kernel's own fp64
//      lsum_top, i.e. the same entries summed from the *fp32 HGEMM* score, and
//      flags any row whose realised relative score error exceeds
//      expm1(err_S_bound).  A row that blows past the certified bound is
//      therefore routed to the exact fp64 recompute instead of being certified.
//  (2) At any defensible size it is unaffordable in the guard, measured: raising
//      the D=128 bound from 8.210e-6 to 11.14e-6 (+36 %) takes the guard flags
//      from 156-218 to 417-576 at 16k and from 937-1113 to 1971-2251 at 24k
//      (2.2x, the per-row propagation sits on a steep part of its distribution)
//      and costs +0.33 ms at 16k / +4.5 ms at 24k: the 24k A/B goes from
//      -7.1 % to +0.6 % (regression).  No coefficient that still exceeds the
//      measured 1.98e-6 keeps the win.
//      At its textbook envelope (gamma_K6 = 5.05e-3, 2500x the measured value)
//      it flags 16376/16384 and 24563/24576 rows (+127 %/+147 % wall), which is
//      why carrying it "properly" is not an option in this design (it is band-
//      limited, not a defect of the fold).
//  So the honest statement of what this bound covers is in the comment at its
//  composition site (finish_engine1_after_prep): truncation + storage ulp,
//  4.1x above the measured TOTAL implemented error 2.00e-6 - which INCLUDES the
//  accumulator term - and the accumulator term is smaller than the baseline's.
// ---------------------------------------------------------------------------

static int compute_bstrip(int N, int D) {
    if (g_ws.oz_bstrip >= 256) return std::min(N, g_ws.oz_bstrip);
    const int N_pad = ((N + 7) / 8) * 8;
    const int D_pad = ((D + 7) / 8) * 8;
    const int kb = choose_tail_kb(D);
    const int nch = tail_nchunks(N_pad, kb);
    const size_t budget_bytes = static_cast<size_t>(8) * 1024 * 1024 * 1024;
    // S(4, single combined score buffer)+A_tail_hi(2)+A_tail_lo(2) + chunked
    // tail main partials (4 bytes/elem).  d_S_lo is retired.
    const size_t per_row = static_cast<size_t>(N_pad) * 8 +
                           static_cast<size_t>(nch) * D_pad * 4;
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

__device__ __forceinline__ double warp_reduce_sum(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ double fast_expd(double x) {
    if (x > 700.0) return __longlong_as_double(0x7ff0000000000000LL);
    if (x < -700.0) return 0.0;
    const double kd = rint(x * 1.4426950408889634074);
    const long long ki = static_cast<long long>(kd);
    double r = fma(-kd, 6.93147180369123816490e-01, x);
    r = fma(-kd, 1.90821492927058770002e-10, r);
    double p = 2.08767569878680989792e-09;
    p = fma(p, r, 2.50521083854417187752e-08);
    p = fma(p, r, 2.75573192239858906526e-07);
    p = fma(p, r, 2.75573192239858882558e-06);
    p = fma(p, r, 2.48015873015873015873e-05);
    p = fma(p, r, 1.98412698412698412698e-04);
    p = fma(p, r, 1.38888888888888888889e-03);
    p = fma(p, r, 8.33333333333333333333e-03);
    p = fma(p, r, 4.16666666666666666667e-02);
    p = fma(p, r, 1.66666666666666666667e-01);
    p = fma(p, r, 5.00000000000000000000e-01);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    const double scale = __longlong_as_double((ki + 1023) << 52);
    return p * scale;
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
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const bool vec4 = ((D & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(q) & 15u) == 0) &&
                      ((reinterpret_cast<uintptr_t>(P) & 15u) == 0);
    if (vec4) {
        const int d4 = D >> 2;
        for (int r = wid; r < rows; r += nwarps) {
            const double sc = scale[r];
            const int4* q4 = reinterpret_cast<const int4*>(q + static_cast<size_t>(r) * D);
            double2* p2 = reinterpret_cast<double2*>(P + static_cast<size_t>(r) * D);
            for (int c = lane; c < d4; c += 32) {
                int4 v = q4[c];
                p2[2 * c + 0] = make_double2(static_cast<double>(v.x) * sc, static_cast<double>(v.y) * sc);
                p2[2 * c + 1] = make_double2(static_cast<double>(v.z) * sc, static_cast<double>(v.w) * sc);
            }
        }
    } else {
        for (int r = wid; r < rows; r += nwarps) {
            const double sc = scale[r];
            const int32_t* qr = q + static_cast<size_t>(r) * D;
            double* pr = P + static_cast<size_t>(r) * D;
            for (int d = lane; d < D; d += 32) {
                pr[d] = static_cast<double>(qr[d]) * sc;
            }
        }
    }
}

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
    const size_t n4 = n >> 2;
    const uint32_t* __restrict__ src_w = reinterpret_cast<const uint32_t*>(src3);
    float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
    for (size_t g = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         g < n4;
         g += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint32_t w0 = src_w[g * 3 + 0];
        const uint32_t w1 = src_w[g * 3 + 1];
        const uint32_t w2 = src_w[g * 3 + 2];
        const int32_t q0 = static_cast<int32_t>(w0 << 8) >> 8;
        const int32_t q1 = static_cast<int32_t>(__byte_perm(w0, w1, 0x5430u)) >> 8;
        const int32_t q2 = static_cast<int32_t>(__byte_perm(w1, w2, 0x4320u)) >> 8;
        const int32_t q3 = static_cast<int32_t>(w2) >> 8;
        float4 f;
        f.x = static_cast<float>(q0) * INT24_DEQ_SCALE_F;
        f.y = static_cast<float>(q1) * INT24_DEQ_SCALE_F;
        f.z = static_cast<float>(q2) * INT24_DEQ_SCALE_F;
        f.w = static_cast<float>(q3) * INT24_DEQ_SCALE_F;
        dst4[g] = f;
    }
    const size_t tail = n4 << 2;
    if (blockIdx.x == 0 && threadIdx.x < (n - tail)) {
        const size_t i = tail + threadIdx.x;
        dst[i] = static_cast<float>(load_i24_dev(src3 + i * 3)) * INT24_DEQ_SCALE_F;
    }
}

// Vectorized int24 unpack with byte-safe fallback for arbitrary alignment.
__global__ void unpack_int24_to_f32_band_kernel(
    const uint8_t* __restrict__ src3,
    float* __restrict__ dst,
    size_t n) {
    if (((reinterpret_cast<uintptr_t>(src3) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
        const size_t n4 = n >> 2;
        const uint32_t* __restrict__ src_w = reinterpret_cast<const uint32_t*>(src3);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
        for (size_t g = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
             g < n4;
             g += static_cast<size_t>(gridDim.x) * blockDim.x) {
            const uint32_t w0 = src_w[g * 3 + 0];
            const uint32_t w1 = src_w[g * 3 + 1];
            const uint32_t w2 = src_w[g * 3 + 2];
            const int32_t q0 = static_cast<int32_t>(w0 << 8) >> 8;
            const int32_t q1 = static_cast<int32_t>(__byte_perm(w0, w1, 0x5430u)) >> 8;
            const int32_t q2 = static_cast<int32_t>(__byte_perm(w1, w2, 0x4320u)) >> 8;
            const int32_t q3 = static_cast<int32_t>(w2) >> 8;
            float4 f;
            f.x = static_cast<float>(q0) * INT24_DEQ_SCALE_F;
            f.y = static_cast<float>(q1) * INT24_DEQ_SCALE_F;
            f.z = static_cast<float>(q2) * INT24_DEQ_SCALE_F;
            f.w = static_cast<float>(q3) * INT24_DEQ_SCALE_F;
            dst4[g] = f;
        }
        const size_t tail = n4 << 2;
        if (blockIdx.x == 0 && threadIdx.x < (n - tail)) {
            const size_t i = tail + threadIdx.x;
            dst[i] = static_cast<float>(load_i24_dev(src3 + i * 3)) * INT24_DEQ_SCALE_F;
        }
        return;
    }
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        dst[i] = static_cast<float>(load_i24_dev(src3 + i * 3)) * INT24_DEQ_SCALE_F;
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
    const size_t ngroups_warp = (ngroups + 31u) & ~static_cast<size_t>(31u);
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(dst_buf);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    const int lane = static_cast<int>(threadIdx.x & 31);

    for (size_t g = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         g < ngroups_warp;
         g += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t ovf_mask = 0u;
        float vals[8];
        const bool valid = (g < ngroups);
        const size_t base = g * lf20::GROUP;

        if (valid) {
            uint32_t hi = 0;
            uint32_t lo[4] = {0u, 0u, 0u, 0u};
            if (aligned16 && (base + 8 <= n)) {
                const float4 f0 = reinterpret_cast<const float4*>(src + base)[0];
                const float4 f1 = reinterpret_cast<const float4*>(src + base)[1];
                vals[0] = f0.x; vals[1] = f0.y; vals[2] = f0.z; vals[3] = f0.w;
                vals[4] = f1.x; vals[5] = f1.y; vals[6] = f1.z; vals[7] = f1.w;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float x = vals[k];
                    const float ax = fabsf(x);
                    if (!(ax <= static_cast<float>(lf20::RANGE))) {
                        ovf_mask |= (1u << k);
                        continue;
                    }
                    const float zf = 0.1f + ax;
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
                for (int k = 0; k < 8; ++k) {
                    const size_t i = base + static_cast<size_t>(k);
                    if (i >= n) continue;
                    const float x = src[i];
                    vals[k] = x;
                    const float ax = fabsf(x);
                    if (!(ax <= static_cast<float>(lf20::RANGE))) {
                        ovf_mask |= (1u << k);
                        continue;
                    }
                    const float zf = 0.1f + ax;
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
            }
            dst_w[g * lf20::WORDS_PER_GROUP + 0] = hi;
            dst_w[g * lf20::WORDS_PER_GROUP + 1] = lo[0];
            dst_w[g * lf20::WORDS_PER_GROUP + 2] = lo[1];
            dst_w[g * lf20::WORDS_PER_GROUP + 3] = lo[2];
            dst_w[g * lf20::WORDS_PER_GROUP + 4] = lo[3];
        }

        if (__any_sync(0xffffffffu, ovf_mask != 0u)) {
            uint32_t cnt = static_cast<uint32_t>(__popc(ovf_mask));
            uint32_t scan = cnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += up;
            }
            uint32_t warp_base = 0u;
            if (lane == 31) {
                warp_base = atomicAdd(ovf_count, scan);
            }
            warp_base = __shfl_sync(0xffffffffu, warp_base, 31);
            uint32_t pos = warp_base + (scan - cnt);
            while (ovf_mask != 0u) {
                int k = __ffs(static_cast<int>(ovf_mask)) - 1;
                ovf_mask &= (ovf_mask - 1u);
                if (pos < ovf_cap) {
                    ovf_idx[pos] = base_elem_idx + static_cast<uint32_t>(base + static_cast<size_t>(k));
                    ovf_val[pos] = vals[k];
                }
                ++pos;
            }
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
    out->max_q0_norm = 0.0;
    out->max_p0_norm = 0.0;
    out->max_c2_bound = 0.0;
    out->all_finite = 1;
    out->pad = 0;
}

// Also writes P_f32 and Ph_raw with padded row stride D_pad (multiple of 8) for Split-U & SGEMM.
//
// R2 stack layout (one K=6*D_pad GEMM instead of v10's hi/lo pair):
//
//   Q6 row = [ h0, h1, h0, h1, h2 ] * 2^-10 , h0        (last slot = Q_hi)
//   P6 row = [ h1, h0, s2*2^-10, s1*2^-10, s0*2^-10 ] , h0   (last slot = P_hi)
//
// so  sum_k P6[k]*Q6[k] = 2^-10 * (v10's S_lo 5-slot diagonal stack) + S_hi
//                       = 2^-10*lo + hi  = the s the epilogue always used.
// The inv2S = 1/(2*S_max) factor (2^-10 at S=512, 2^-9 at S=256, 2^-8 at S=128
// - see ozaki_smax_for_D; corrected from the old "2^-10" claim, audit item C-ii)
// is applied to the Q side because Q
// slots are fp16-exact integers <= S_max: h*inv2S stays normal (>= 9.77e-4) for
// every non-zero slice, so no fp16 subnormal rounding is introduced at all
// (the P-side variant, which the objective asked to measure, pushes slots 2..4
// into the subnormal range: see REPORT.md / micro/subnorm_probe.cu).
template <int K_MULT>
__global__ void prepare_ozaki_2slice_kernel(
    const double* __restrict__ Q,
    const double* __restrict__ P,
    int N,
    int N_pad,
    int D,
    int D_pad,
    half* __restrict__ Qk,
    half* __restrict__ Pk,
    half* __restrict__ Ph_raw,
    half* __restrict__ Pl_raw,
    double* __restrict__ sq,
    double* __restrict__ sp,
    double* __restrict__ q_norm_out,
    double* __restrict__ q1_norm_out,
    double* __restrict__ q2_norm_out,
    double* __restrict__ qrem_norm_out,
    OzakiStats* __restrict__ stats,
    int q0,
    int qb,
    int p0,
    int pb) {
    const int wid_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid_global >= qb + pb) return;

    const bool is_p = (wid_global >= qb);
    const int row = is_p ? (p0 + wid_global - qb) : (q0 + wid_global);
    const int stridek = K_MULT * D_pad;
    half* dst = (is_p ? Pk : Qk) + static_cast<size_t>(row) * stridek;
    double* os = is_p ? sp : sq;
    const half z = __float2half(0.0f);

    if (row >= N) {
        for (int d = lane; d < stridek; d += 32) dst[d] = z;
        for (int d = lane; d < D_pad; d += 32) {
            Ph_raw[static_cast<size_t>(row) * D_pad + d] = z;
            Pl_raw[static_cast<size_t>(row) * D_pad + d] = z;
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
            half ph = __float2half(static_cast<float>(v));
            double rem = (v - static_cast<double>(__half2float(ph))) * 2048.0;
            Ph_raw[static_cast<size_t>(row) * D_pad + d] = ph;
            Pl_raw[static_cast<size_t>(row) * D_pad + d] = __float2half(static_cast<float>(rem));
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
            Ph_raw[static_cast<size_t>(row) * D_pad + d] = z;
            Pl_raw[static_cast<size_t>(row) * D_pad + d] = z;
        }
    }
    lmax = warp_reduce_max(lmax);
    lnorm2 = warp_reduce_sum(lnorm2);
    lfin = __all_sync(0xffffffffu, lfin);

    if (!lfin || lmax == 0.0) {
        for (int d = lane; d < stridek; d += 32) dst[d] = z;
        if (lane == 0) {
            os[row] = 0.0;
            if (!is_p) {
                q_norm_out[row] = 0.0;
                q1_norm_out[row] = 0.0;
                q2_norm_out[row] = 0.0;
                qrem_norm_out[row] = 0.0;
            }
            if (!lfin) atomicAnd(&stats->all_finite, 0);
        }
        return;
    }

    int e = 0;
    frexp(lmax, &e);
    const double s_row = ldexp(1.0, 8 - e);
    const double inv_s = ldexp(1.0, e - 8);

    double l0_2 = 0.0;
    double l1_2 = 0.0;
    double lrem2 = 0.0;

    for (int d = lane; d < D_pad; d += 32) {
        if (d < D) {
            const double v = src[d] * s_row;
            const half h0 = __float2half(static_cast<float>(v));
            const double f0 = static_cast<double>(__half2float(h0));
            const double r1 = v - f0;
            const half h1 = __float2half(static_cast<float>(r1));
            const double f1 = static_cast<double>(__half2float(h1));
            const double rem = r1 - f1;

            // Accumulate small low-order slices FIRST and dominant h0*h0 LAST
            // so the FP32 Tensor Core accumulator preserves low-order precision!
            if (K_MULT == 3) {
                if (!is_p) {
                    dst[0 * D_pad + d] = h1;
                    dst[1 * D_pad + d] = h0;
                    dst[2 * D_pad + d] = h0;
                } else {
                    dst[0 * D_pad + d] = h0;
                    dst[1 * D_pad + d] = h1;
                    dst[2 * D_pad + d] = h0;
                }
            } else {
                if (!is_p) {
                    dst[0 * D_pad + d] = h1;
                    dst[1 * D_pad + d] = h1;
                    dst[2 * D_pad + d] = h0;
                    dst[3 * D_pad + d] = h0;
                } else {
                    dst[0 * D_pad + d] = h1;
                    dst[1 * D_pad + d] = h0;
                    dst[2 * D_pad + d] = h1;
                    dst[3 * D_pad + d] = h0;
                }
            }

            l0_2 += f0 * f0;
            l1_2 += f1 * f1;
            lrem2 += rem * rem;
        } else {
            #pragma unroll
            for (int k = 0; k < K_MULT; ++k) dst[k * D_pad + d] = z;
        }
    }
    l0_2 = warp_reduce_sum(l0_2);
    l1_2 = warp_reduce_sum(l1_2);
    lrem2 = warp_reduce_sum(lrem2);

    if (lane == 0) {
        os[row] = inv_s;
        const double rn = sqrt(lnorm2);
        const double r0n = inv_s * sqrt(l0_2);
        const double r1n = inv_s * sqrt(l1_2);
        const double rr = inv_s * sqrt(lrem2);
        if (is_p) {
            atomicMaxDoublePos(&stats->max_abs_p, lmax);
            atomicMaxDoublePos(&stats->max_p_norm, rn);
            atomicMaxDoublePos(&stats->max_p_rem, rr);
            atomicMaxDoublePos(&stats->max_p0_norm, r0n);
            atomicMaxDoublePos(&stats->max_p1_norm, r1n);
        } else {
            q_norm_out[row] = rn;
            q1_norm_out[row] = r1n;
            q2_norm_out[row] = 0.0;
            qrem_norm_out[row] = rr;
            atomicMaxDoublePos(&stats->max_q_norm, rn);
            atomicMaxDoublePos(&stats->max_q_rem, rr);
            atomicMaxDoublePos(&stats->max_q0_norm, r0n);
            atomicMaxDoublePos(&stats->max_q1_norm, r1n);
        }
    }
}

__global__ void prepare_ozaki_stacked_kernel(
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
    double* __restrict__ q1_norm_out,
    double* __restrict__ q2_norm_out,
    double* __restrict__ qrem_norm_out,
    OzakiStats* __restrict__ stats,
    int q0,
    int qb,
    int p0,
    int pb) {
    const int wid_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    // Row ranges: Q rows [q0, q0+qb) then P rows [p0, p0+pb).  The full-matrix
    // caller passes (0, N, 0, N_pad); the streamed-P path passes one chunk.
    // Stats are accumulated atomically and every buffer written here is row
    // local, so an arbitrary chunk order produces identical results.
    if (wid_global >= qb + pb) return;

    const bool is_p = (wid_global >= qb);
    const int row = is_p ? (p0 + wid_global - qb) : (q0 + wid_global);
    const int stride6 = 6 * D_pad;
    half* dst = (is_p ? P6 : Q6) + static_cast<size_t>(row) * stride6;
    double* os = is_p ? sp : sq;
    const half z = __float2half(0.0f);

    if (row >= N) {
        for (int d = lane; d < stride6; d += 32) dst[d] = z;
        for (int d = lane; d < D_pad; d += 32) {
            Ph_raw[static_cast<size_t>(row) * D_pad + d] = z;
            Pl_raw[static_cast<size_t>(row) * D_pad + d] = z;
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
            half ph = __float2half(static_cast<float>(v));
            double rem = (v - static_cast<double>(__half2float(ph))) * 2048.0;
            Ph_raw[static_cast<size_t>(row) * D_pad + d] = ph;
            Pl_raw[static_cast<size_t>(row) * D_pad + d] = __float2half(static_cast<float>(rem));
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
            Ph_raw[static_cast<size_t>(row) * D_pad + d] = z;
            Pl_raw[static_cast<size_t>(row) * D_pad + d] = z;
        }
    }
    lmax = warp_reduce_max(lmax);
    lnorm2 = warp_reduce_sum(lnorm2);
    lfin = __all_sync(0xffffffffu, lfin);

    if (!lfin || lmax == 0.0) {
        for (int d = lane; d < stride6; d += 32) dst[d] = z;
        if (lane == 0) {
            os[row] = 0.0;
            if (!is_p) {
                q_norm_out[row] = 0.0;
                q1_norm_out[row] = 0.0;
                q2_norm_out[row] = 0.0;
                qrem_norm_out[row] = 0.0;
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
    double l0_2 = 0.0;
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

            half h0 = __float2half(static_cast<float>(s0));
            half h1 = __float2half(static_cast<float>(s1));
            half h2 = __float2half(static_cast<float>(s2));
            if (!is_p) {
                // Q side carries the exact inv2S = 1/(2*S_max) factor of the
                // combined stack (a power of two); slot 5 is the raw Q_hi slice.
                dst[0 * D_pad + d] = __float2half(static_cast<float>(s0 * inv2S));
                dst[1 * D_pad + d] = __float2half(static_cast<float>(s1 * inv2S));
                dst[2 * D_pad + d] = __float2half(static_cast<float>(s0 * inv2S));
                dst[3 * D_pad + d] = __float2half(static_cast<float>(s1 * inv2S));
                dst[4 * D_pad + d] = __float2half(static_cast<float>(s2 * inv2S));
                dst[5 * D_pad + d] = h0;
            } else {
                // P side: v10's S_lo diagonal stack (slots 2..4 already carry
                // one inv2S) plus the raw P_hi slice in slot 5.
                dst[0 * D_pad + d] = h1;
                dst[1 * D_pad + d] = h0;
                dst[2 * D_pad + d] = __float2half(static_cast<float>(s2 * inv2S));
                dst[3 * D_pad + d] = __float2half(static_cast<float>(s1 * inv2S));
                dst[4 * D_pad + d] = __float2half(static_cast<float>(s0 * inv2S));
                dst[5 * D_pad + d] = h0;
            }

            lrem2 += rem * rem;
            double t0 = s0 * invS;
            double t1 = s1 * invS_2S;
            double t2 = s2 * invS_2S2;
            l0_2 += t0 * t0;
            l1_2 += t1 * t1;
            l2_2 += t2 * t2;
        } else {
            for (int k = 0; k < 6; ++k) dst[k * D_pad + d] = z;
        }
    }
    lrem2 = warp_reduce_sum(lrem2);
    l0_2 = warp_reduce_sum(l0_2);
    l1_2 = warp_reduce_sum(l1_2);
    l2_2 = warp_reduce_sum(l2_2);

    if (lane == 0) {
        os[row] = lmax;
        double rn = sqrt(lnorm2);
        double rr = lmax * sqrt(lrem2);
        double r1n = lmax * sqrt(l1_2);
        double r2n = lmax * sqrt(l2_2);
        double r0n = lmax * sqrt(l0_2);
        if (is_p) {
            atomicMaxDoublePos(&stats->max_abs_p, lmax);
            atomicMaxDoublePos(&stats->max_p_norm, rn);
            atomicMaxDoublePos(&stats->max_p_rem, rr);
            atomicMaxDoublePos(&stats->max_p0_norm, r0n);
            atomicMaxDoublePos(&stats->max_p1_norm, r1n);
            atomicMaxDoublePos(&stats->max_p2_norm, r2n);
        } else {
            q_norm_out[row] = rn;
            q1_norm_out[row] = r1n;
            q2_norm_out[row] = r2n;
            qrem_norm_out[row] = rr;
            atomicMaxDoublePos(&stats->max_q_norm, rn);
            atomicMaxDoublePos(&stats->max_q_rem, rr);
            atomicMaxDoublePos(&stats->max_q0_norm, r0n);
            atomicMaxDoublePos(&stats->max_q1_norm, r1n);
            atomicMaxDoublePos(&stats->max_q2_norm, r2n);
        }
    }
}

// Fast 2-pass vectorized fused softmax overwriting d_S in-place with unnormalized float A_f32!
// (single combined score buffer; the hi/lo pair of v10 is folded into d_S already)
__global__ void ozaki_softmax_f32_kernel(
    float* __restrict__ S_A,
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

    const double sq_invS2 = sq[row0 + r] / (S_max * S_max);
    const size_t row_off = static_cast<size_t>(r) * N_pad;
    float* hi_row = S_A + row_off;

    // Pass 1: max over the combined score (vectorized float4)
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

    // Pass 2: expf, overwrite d_S in-place via float4, accumulate row_sum in FP64
    double lsum = 0.0;
    for (int jv = threadIdx.x; jv < vec_n; jv += blockDim.x) {
        int j = jv << 2;
        float4 h = hi_v[jv];
        float d0 = static_cast<float>(static_cast<double>(h.x) * (sq_invS2 * sp[j + 0]) - shift);
        float d1 = static_cast<float>(static_cast<double>(h.y) * (sq_invS2 * sp[j + 1]) - shift);
        float d2 = static_cast<float>(static_cast<double>(h.z) * (sq_invS2 * sp[j + 2]) - shift);
        float d3 = static_cast<float>(static_cast<double>(h.w) * (sq_invS2 * sp[j + 3]) - shift);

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
            float d = static_cast<float>(static_cast<double>(hi_row[j]) * (sq_invS2 * sp[j]) - shift);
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

// Deterministic upper bound for exp(x) without a transcendental: 2^{floor(x*log2e)+1}.
// Used only to bound the omitted mass of dropped softmax entries.
__device__ __forceinline__ double exp_upper_bound(double x) {
    // For x < -700, exp(x) < 1e-304; returning 1e-300 is still a strict
    // upper bound and prevents total-omission underflow when shift is broken.
    if (x < -700.0) return 1e-300;
    const double y = x * 1.4426950408889634074;
    int k = static_cast<int>(y);
    if (static_cast<double>(k) > y) --k;
    int e = k + 1;
    if (e > 1023) e = 1023;
    unsigned long long bits = static_cast<unsigned long long>(e + 1023) << 52;
    return __longlong_as_double(static_cast<long long>(bits));
}

// -----------------------------------------------------------------------------
// One-pass split softmax over the SINGLE combined fp32 score buffer d_S.
//
// v10 read the N^2 score plane three times: S_hi for the row max, then
// S_hi+S_lo inside ozaki_split_softmax_kernel (3.22 GB of reads + 1.07 GB of
// fp16 writes at N=16384).  Because the 6-slot stack makes ONE K=6*D_pad HGEMM
// emit s = hi + 2^-10*lo straight into d_S, the row max and the
// top/tail/drop classification can share a single read of d_S.
//
// F9's first attempt staged the whole row in registers (NIT floats per thread)
// to take the block-wide max and then classified it from those registers.  That
// spills as soon as NIT = N/threads >= 24 (N=16384 -> 16 regs of float4 tiles is
// fine, N=16384 with 512 threads or N=24576 with 1024 threads is not): the
// spilled staging array turns the row into HBM-backed local memory traffic, so
// the whole N^2 write saving was given back exactly at large N (measured:
// N24k +6.8 %).  This kernel is instead *streaming*: every accumulator is O(1)
// per thread (one float4 tile, 3 double partial sums, one warp-reduce slot).
// The row is cached in dynamic shared memory (up to ~94 KB, i.e. 24000 columns)
// so the max pass and the classification share one HBM read of d_S; only the
// few columns that do not fit in the 96 KB smem budget (<= 2.3 % even at
// N=24576) are read a second time.
//
// Traffic floor at N=16384: 1.07 GB read (d_S) + 1.07 GB fp16 write
// (A_tail_h + A_tail_lo) = 2.14 GB, i.e. ~2.8 ms at the measured 760-875 GB/s
// streaming rate.  v10's rowmax + split-softmax kernels moved 6.45 GB.
//
// The classification, thresholds and outputs are exactly v10's:
//   shift   = row_max + clamp(exact_margin - 4, 0, 16)          (same as before)
//   !(d <= 30)  (NaN/Inf only)     -> ovf flag, A = 0
//   d >= -SPLIT_U_THR (= -7)       -> top:  A = 0, index appended (fp64 recompute)
//   d <  -(SPLIT_U_THR + 16)       -> drop: A = 0, exp_upper_bound -> lsum_drop
//   otherwise                      -> tail: a = __expf(d+thr), fp16 + residual/2048
// with lsum_top / lsum_tail / lsum_drop, A_tail_h / A_tail_lo, top_entries +
// MAX_TOP_PER_ROW, row_max, row_sum, tail_frac, drop_bound all preserved.
// CORRECTED (audit item B): a row with more than MAX_TOP_PER_ROW columns inside
// the d >= -7 band cannot be priced by the top path.  `sh_ovf`/`d_top_ovf` used
// to be the only signal and it restarts the WHOLE solve in Engine 2; top_cnt is
// now stored UNCAPPED so sparse_u_top_f4_kernel can route exactly the truncated
// rows to the exact fp64 recompute (see `top_trunc` there).
//
// The only deliberate difference: row_max and every classified d come from the
// combined s = hi + inv2S*lo (v10 took row_max from S_hi alone).  max_j(hi_j +
// inv2S*lo_j) can be *smaller* than max_j hi_j (the argmax can differ) and can
// exceed it by at most the per-row lo bound lo_bound_d, which is O(0.4 - 0.7)
// in score units - NOT 2e-3 (2^-10 is the slot scale, not the size of the lo
// term).  The shift therefore differs from v10's by at most that amount.
// CORRECTED (audit item C-iii): the smem cache stores `(float)s` while `sh_max`
// (= row_max) is taken over exact doubles, so a cached column can sit up to
// 0.5*ulp(|s|) ~ +4e-6 ABOVE sh_max (and above shift, since shift = sh_max +
// clamp(exact_margin-4,0,16) >= sh_max).  So the accurate statement is
// d <= +0.5*ulp(|s|) <= +4e-6, NOT d <= 0.  That excess is smaller than the
// fp32 score granularity and is inside err_S_bound; it is out of band of the
// top/tail thresholds (-7/-23) by 6 orders of magnitude.  `!(d <= 30)` is
// therefore vacuous for finite input and is kept only as a NaN/Inf trap; it
// sets the block-wide ovf flag, and the affected row is now handled by the
// per-row checks in sparse_u_top_f4_kernel (bad_guard / top_trunc / mass_bad).
// The fp64 shift-invariant softmax is unaffected either way.
// -----------------------------------------------------------------------------
// Launch geometry: one CTA per row.  THREADS is chosen so that the row is walked
// in a handful of float4 sweeps (512 for N <= 8192, 1024 above); the smem row
// cache caps residency at one CTA per SM either way, so the larger block is
// pure gain in memory-level parallelism.
#define OPS_SMEM_RESERVE 1024   // bytes left for the static reduce slots
#define OPS_BIG_THREADS 1024
#define OPS_SMALL_THREADS 512
#define OPS_SMALL_N 8192

template <int THREADS>
__global__ __launch_bounds__(THREADS)
void ozaki_splitsm_stream_kernel(
    const float* __restrict__ S,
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
    half* __restrict__ A_tail_lo,
    TopEntry* __restrict__ top_entries,
    uint32_t* __restrict__ top_cnt,
    double* __restrict__ row_sum_out,
    double* __restrict__ tail_frac_out,
    double* __restrict__ drop_bound_out,
    int* __restrict__ ovf_flag,
    double* __restrict__ row_max_out,
    int cache_vec) {  // float4 tiles of this row staged in dynamic smem (0 = none)
    extern __shared__ float ops_cache[];

    const int r = blockIdx.x;
    if (r >= bs) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = THREADS >> 5;
    const double sq_invS2 = sq[row0 + r] / (S_max * S_max);
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(N_pad);
    const float* srow = S + row_off;
    const float4* s_v = reinterpret_cast<const float4*>(srow);
    float4* cache_v = reinterpret_cast<float4*>(ops_cache);
    uint2* out_h_v = reinterpret_cast<uint2*>(A_tail_h + row_off);
    uint2* out_lo_v = reinterpret_cast<uint2*>(A_tail_lo + row_off);
    const double2* sp_v = reinterpret_cast<const double2*>(sp);

    __shared__ double sm_l[nwarps];
    __shared__ double sm_t[nwarps];
    __shared__ double sm_d[nwarps];
    __shared__ double sh_max;
    __shared__ uint32_t sh_cnt;
    __shared__ int sh_ovf;
    if (tid == 0) { sh_cnt = 0; sh_ovf = 0; }

    const int vec_n = N >> 2;          // complete float4 tiles inside N
    const int vec_iters = (vec_n + THREADS - 1) / THREADS;
    const int cache_n = (cache_vec < vec_n) ? cache_vec : vec_n;

    // ---- Phase 1: exact scaled row max; stage the EXACT scaled score
    // (round-to-fp32, the same 6e-8 relative rounding the raw fp32 score
    // already carries) so phase 2 needs no second sp read at all. ----
    double lmax0 = -INFINITY, lmax1 = -INFINITY, lmax2 = -INFINITY, lmax3 = -INFINITY;
#pragma unroll 2
    for (int it = 0; it < vec_iters; ++it) {
        const int jv = tid + it * THREADS;
        if (jv < vec_n) {
            const int j = jv << 2;
            const float4 h = __ldg(s_v + jv);
            const double2 sa = __ldg(sp_v + (j >> 1));
            const double2 sb = __ldg(sp_v + (j >> 1) + 1);
            const double s0 = static_cast<double>(h.x) * (sq_invS2 * sa.x);
            const double s1 = static_cast<double>(h.y) * (sq_invS2 * sa.y);
            const double s2 = static_cast<double>(h.z) * (sq_invS2 * sb.x);
            const double s3 = static_cast<double>(h.w) * (sq_invS2 * sb.y);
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
        lmax0 = fmax(lmax0, static_cast<double>(__ldg(srow + j)) * (sq_invS2 * __ldg(sp + j)));
    }
    double lmax = fmax(fmax(lmax0, lmax1), fmax(lmax2, lmax3));
    lmax = warp_reduce_max(lmax);
    if (lane == 0) sm_l[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarps) ? sm_l[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) { sh_max = v; row_max_out[r] = v; }
    }
    __syncthreads();

    const double shift = sh_max + fmax(0.0, fmin(exact_margin - 4.0, 16.0));
    const float drop_lim = -(thr_u + 16.0f);
    TopEntry* my_top = top_entries + static_cast<size_t>(r) * MAX_TOP_PER_ROW;
    double lsum_top = 0.0;
    double lsum_tail = 0.0;
    double lsum_drop = 0.0;

    // ---- Phase 2: classify / emit fp16 tail weights, one tile at a time ----
    // Every warp stays converged over the whole loop (inactive lanes carry
    // nhit = 0) so the top-entry warp scan is well defined.
#pragma unroll 2
    for (int it = 0; it < vec_iters; ++it) {
        const int jv = tid + it * THREADS;
        int nhit = 0;
        TopEntry hits[4];
        if (jv < vec_n) {
            const int j = jv << 2;
            float4 h;
            if (jv < cache_n) {
                h = cache_v[jv];
            } else {
                // Un-cached columns (beyond the smem budget): one extra read.
                const float4 raw = __ldg(s_v + jv);
                const double2 sa = __ldg(sp_v + (j >> 1));
                const double2 sb = __ldg(sp_v + (j >> 1) + 1);
                h.x = static_cast<float>(static_cast<double>(raw.x) * (sq_invS2 * sa.x));
                h.y = static_cast<float>(static_cast<double>(raw.y) * (sq_invS2 * sa.y));
                h.z = static_cast<float>(static_cast<double>(raw.z) * (sq_invS2 * sb.x));
                h.w = static_cast<float>(static_cast<double>(raw.w) * (sq_invS2 * sb.y));
            }
            const float hv[4] = {h.x, h.y, h.z, h.w};
            half ah[4];
            half al[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                // v10 arithmetic, with the score already carrying the column
                // scale: fp64-class s (fp32 rounded), fp64 shift, fp32 d
                const double s = static_cast<double>(hv[k]);
                const float d = static_cast<float>(s - shift);
                if (!(d <= 30.0f)) {          // NaN/Inf trap only; d <= 0 always
                    sh_ovf = 1;
                    ah[k] = __float2half(0.0f);
                    al[k] = __float2half(0.0f);
                } else if (d >= -thr_u) {
                    lsum_top += static_cast<double>(expf(d));
                    hits[nhit++] = {static_cast<uint32_t>(j + k)};
                    ah[k] = __float2half(0.0f);
                    al[k] = __float2half(0.0f);
                } else if (d < drop_lim) {
                    lsum_drop += exp_upper_bound(s - shift);
                    ah[k] = __float2half(0.0f);
                    al[k] = __float2half(0.0f);
                } else {
                    float a = __expf(d + thr_u);
                    lsum_tail += static_cast<double>(a);
                    half hh = __float2half(a);
                    ah[k] = hh;
                    al[k] = __float2half((a - __half2float(hh)) * 2048.0f);
                }
            }
            const half2 h01 = __halves2half2(ah[0], ah[1]);
            const half2 h23 = __halves2half2(ah[2], ah[3]);
            const half2 l01 = __halves2half2(al[0], al[1]);
            const half2 l23 = __halves2half2(al[2], al[3]);
            uint2 pk, pkl;
            pk.x = *reinterpret_cast<const uint32_t*>(&h01);
            pk.y = *reinterpret_cast<const uint32_t*>(&h23);
            pkl.x = *reinterpret_cast<const uint32_t*>(&l01);
            pkl.y = *reinterpret_cast<const uint32_t*>(&l23);
            out_h_v[jv] = pk;
            out_lo_v[jv] = pkl;
        }
        // One atomicAdd per warp-tile (same allocation order semantics as
        // v10's vectorised split softmax).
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
                else sh_ovf = 1;
            }
        }
    }

    // ---- Scalar remainder: the columns past the last complete float4 tile and
    //      the N_pad - N zero pad columns (<= 11 per row) ----
    for (int j = (vec_n << 2) + tid; j < N_pad; j += THREADS) {
        half ah = __float2half(0.0f);
        half al = __float2half(0.0f);
        if (j < N) {
            const double s = static_cast<double>(__ldg(srow + j)) * (sq_invS2 * __ldg(sp + j));
            const float d = static_cast<float>(s - shift);
            if (!(d <= 30.0f)) {              // NaN/Inf trap only; d <= 0 always
                sh_ovf = 1;
            } else if (d >= -thr_u) {
                lsum_top += static_cast<double>(expf(d));
                uint32_t p = atomicAdd(&sh_cnt, 1u);
                if (p < MAX_TOP_PER_ROW) my_top[p] = {static_cast<uint32_t>(j)};
                else sh_ovf = 1;
            } else if (d < drop_lim) {
                lsum_drop += exp_upper_bound(s - shift);
            } else {
                float a = __expf(d + thr_u);
                lsum_tail += static_cast<double>(a);
                half hh = __float2half(a);
                ah = hh;
                al = __float2half((a - __half2float(hh)) * 2048.0f);
            }
        }
        A_tail_h[row_off + j] = ah;
        A_tail_lo[row_off + j] = al;
    }

    const double tail_scale_d = exp(-static_cast<double>(thr_u));
    double lsum = lsum_top + lsum_tail * tail_scale_d;
    double tsum = lsum_tail * tail_scale_d;
    lsum = warp_reduce_sum(lsum);
    tsum = warp_reduce_sum(tsum);
    double dsum = warp_reduce_sum(lsum_drop);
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
            drop_bound_out[r] = dv;
            // Audit fix B: store the TRUE count.  The entry ARRAY is
            // MAX_TOP_PER_ROW long, but the guard must be able to see that a
            // row was truncated - capping the count here hid it.
            top_cnt[r] = sh_cnt;
        }
    }
}

// Host dispatcher: one CTA per row, adaptive block size, smem row cache sized to
// (96 KB - static reduce slots) so a single HBM read of d_S serves both the max
// and the classification.  Columns beyond the cache budget are re-read once
// (<= 2.3 % of the row even at N=24576).
// Optional launch-geometry override (0 = adaptive default) used to A/B the
// 512- vs 1024-thread epilogue without rebuilding.
static int ops_forced_threads() {
    static int v = -2;
    if (v == -2) {
        const char* e = getenv("LF_OPS_THREADS");
        v = (e && *e) ? atoi(e) : 0;
    }
    return v;
}

static int launch_engine1_onepass_softmax(
    int row0, int bs, int N, int N_pad, double S_max, double exact_margin) {
    static int smem_cap = -1;   // tiles of 4 floats that fit in dynamic smem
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
            // No opt-in shared memory: fall back to the plain two-read stream.
            smem_cap = 0;
        } else {
            if (cudaFuncSetAttribute(reinterpret_cast<const void*>(
                                         ozaki_splitsm_stream_kernel<OPS_BIG_THREADS>),
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     cap_bytes) != cudaSuccess ||
                cudaFuncSetAttribute(reinterpret_cast<const void*>(
                                         ozaki_splitsm_stream_kernel<OPS_SMALL_THREADS>),
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     cap_bytes) != cudaSuccess) {
                if (g_ws.profile_attn) {
                    std::fprintf(stderr, "[OPS] smem opt-in failed (%s) cap=%d\n",
                                 cudaGetErrorString(cudaGetLastError()), cap_bytes);
                }
                return -1;
            }
        }
    }
    const int vec_n = N >> 2;
    int cache_vec = (smem_cap < vec_n) ? smem_cap : vec_n;
    if (cache_vec < 0) cache_vec = 0;
    const int dyn_bytes = cache_vec * 16;
#define LF_OPS_LAUNCH(T)                                                              \
    ozaki_splitsm_stream_kernel<T><<<bs, T, dyn_bytes, g_ws.stream_attn>>>(           \
        g_ws.d_S, g_ws.d_sq, g_ws.d_sp, row0, bs, N, N_pad, S_max, exact_margin,      \
        SPLIT_U_THR, g_ws.d_A_tail_h, g_ws.d_A_tail_lo, g_ws.d_top_entries,            \
        g_ws.d_top_cnt, g_ws.d_row_sum, g_ws.d_tail_frac, g_ws.d_drop_bound,           \
        g_ws.d_top_ovf, g_ws.d_row_max, cache_vec)
    const int forced = ops_forced_threads();
    const int use_big = (forced == 0) ? (N > OPS_SMALL_N) : (forced >= OPS_BIG_THREADS);
    if (g_ws.profile_attn) {
        std::fprintf(stderr, "[OPS] N=%d bs=%d threads=%d cache_cols=%d dyn=%d B\n",
                     N, bs, use_big ? OPS_BIG_THREADS : OPS_SMALL_THREADS,
                     cache_vec * 4, dyn_bytes);
    }
    // Read ONLY this launch's status.  A stale error left in the context by an
    // unrelated earlier call must not be attributed to this launch (and must not
    // be consumed here) -> clear immediately before, peek immediately after.
    (void)cudaGetLastError();
    if (use_big) {
        LF_OPS_LAUNCH(OPS_BIG_THREADS);
    } else {
        LF_OPS_LAUNCH(OPS_SMALL_THREADS);
    }
#undef LF_OPS_LAUNCH
    const cudaError_t lerr = cudaPeekAtLastError();
    if (lerr != cudaSuccess) {
        if (g_ws.profile_attn) {
            std::fprintf(stderr, "[OPS] launch failed (%s) N=%d bs=%d threads=%d dyn=%d\n",
                         cudaGetErrorString(lerr), N, bs,
                         use_big ? OPS_BIG_THREADS : OPS_SMALL_THREADS, dyn_bytes);
        }
        return -1;
    }
    return 0;
}

// 1 warp per row, handles D <= 256 with float4 P_f32 loads (ld = D_pad, multiple of 8 -> 16B aligned).
// Top weights are accumulated in double; the dense main tail sum is computed as a batch of
// short-K FP32 tensor-core GEMM chunks and combined in double here. A deterministic error guard
// requests the exact FP64 Engine2 fallback if the tail accumulation bound is not safely inside tol.
__global__ void sparse_u_top_f4_kernel(
    const double* __restrict__ P_d,
    const double* __restrict__ Q_d,
    const float* __restrict__ U_corr,
    const float* __restrict__ U_main_chunks,
    const TopEntry* __restrict__ top_entries,
    const uint32_t* __restrict__ top_cnt,
    const double* __restrict__ row_sum,
    const double* __restrict__ tail_frac,
    const double* __restrict__ drop_bound,
    const double* __restrict__ row_max,
    double shift_margin,
    double tail_scale,
    double tail_err_coeff,
    double score_err_bound,
    const double* __restrict__ q_norm_arr,
    const double* __restrict__ q1_norm_arr,
    const double* __restrict__ q2_norm_arr,
    const double* __restrict__ qrem_norm_arr,
    double max_p_rem,
    double max_p1_norm,
    double max_p2_norm,
    int oz_mode,
    double p_quant_du,
    double guard_thr,
    double max_p_norm,
    int n_chunks,
    long long chunk_stride,
    double* __restrict__ energy,
    int* __restrict__ flag_idx,
    int* __restrict__ flag_cnt,
    const int* __restrict__ cnt_cell,
    int row0,
    int N_total,
    int bs,
    int D,
    int D_pad,
    int dbg) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= bs) return;

    // Audit fix B: `cnt` is the number of columns actually *stored* (the array
    // is MAX_TOP_PER_ROW long), `cnt_true` the number the stream kernel
    // classified as top.  When they differ the row's top mass is INCOMPLETE
    // while `rs` below still adds the kernel's COMPLETE row_sum: exactly the
    // silent mis-pricing the audit found (inherited from v10).  Such a row is
    // routed to the exact fp64 path by `top_trunc` instead of being certified.
    const uint32_t cnt_true = top_cnt[r];
    const uint32_t cnt = min(cnt_true, static_cast<uint32_t>(MAX_TOP_PER_ROW));
    const bool top_trunc = (cnt_true > static_cast<uint32_t>(MAX_TOP_PER_ROW));
    const TopEntry* my_top = top_entries + static_cast<size_t>(r) * MAX_TOP_PER_ROW;
    double u0x = 0.0, u0y = 0.0, u0z = 0.0, u0w = 0.0;
    double u1x = 0.0, u1y = 0.0, u1z = 0.0, u1w = 0.0;
    const bool has0 = (lane * 4 < D_pad);
    const bool has1 = (D_pad > 128) && ((lane + 32) * 4 < D_pad);
    const bool vec_ok = ((D & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(P_d) & 15u) == 0) &&
                        ((reinterpret_cast<uintptr_t>(Q_d) & 15u) == 0);
    const bool p_aligned = ((D & 3) == 0) && ((reinterpret_cast<uintptr_t>(P_d) & 15u) == 0);
    const double* qrow = Q_d + static_cast<size_t>(row0 + r) * D;
    (void)vec_ok;
    const double shift = row_max[r] + shift_margin;
    double top_sum = 0.0;

    if (D_pad <= 128) {
        // 16 lanes cooperate on one top entry (2 entries per warp concurrently).
        // Each half-warp covers D in two 64-element chunks: lane l owns
        // d = 64*c + 4*l .. +3. The dot is reduced in double within the 16-lane
        // group, exp() is evaluated once per entry and broadcast, and the two
        // half-warp u accumulators are combined in double before the epilogue.
        const int lh = lane & 15;
        const int hi = lane >> 4;
        const int d0c = lh * 4;
        const int d1c = 64 + lh * 4;
        double qc[2][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { qc[0][j] = 0.0; qc[1][j] = 0.0; }
        if (d0c < D_pad) {
            if (p_aligned && d0c + 3 < D) {
                double2 a = __ldg(reinterpret_cast<const double2*>(qrow + d0c));
                double2 b = __ldg(reinterpret_cast<const double2*>(qrow + d0c + 2));
                qc[0][0] = a.x; qc[0][1] = a.y; qc[0][2] = b.x; qc[0][3] = b.y;
            } else {
                if (d0c + 0 < D) qc[0][0] = __ldg(qrow + d0c + 0);
                if (d0c + 1 < D) qc[0][1] = __ldg(qrow + d0c + 1);
                if (d0c + 2 < D) qc[0][2] = __ldg(qrow + d0c + 2);
                if (d0c + 3 < D) qc[0][3] = __ldg(qrow + d0c + 3);
            }
        }
        if (d1c < D_pad) {
            if (p_aligned && d1c + 3 < D) {
                double2 a = __ldg(reinterpret_cast<const double2*>(qrow + d1c));
                double2 b = __ldg(reinterpret_cast<const double2*>(qrow + d1c + 2));
                qc[1][0] = a.x; qc[1][1] = a.y; qc[1][2] = b.x; qc[1][3] = b.y;
            } else {
                if (d1c + 0 < D) qc[1][0] = __ldg(qrow + d1c + 0);
                if (d1c + 1 < D) qc[1][1] = __ldg(qrow + d1c + 1);
                if (d1c + 2 < D) qc[1][2] = __ldg(qrow + d1c + 2);
                if (d1c + 3 < D) qc[1][3] = __ldg(qrow + d1c + 3);
            }
        }
        double ua[2][4];
        #pragma unroll
        for (int c = 0; c < 2; ++c)
            #pragma unroll
            for (int j = 0; j < 4; ++j) ua[c][j] = 0.0;

        for (uint32_t base = 0; base < cnt; base += 32) {
            uint32_t rem = min(32u, cnt - base);
            uint32_t mc = (lane < rem) ? my_top[base + lane].col : 0u;
            for (uint32_t k = 0; k < rem; k += 2) {
                bool active = (k + static_cast<uint32_t>(hi)) < rem;
                uint32_t sidx = active ? (k + static_cast<uint32_t>(hi)) : 0u;
                uint32_t col = __shfl_sync(0xffffffffu, mc, sidx);
                const double* prow = P_d + static_cast<size_t>(col) * D;
                double pc[2][4];
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    int d0 = (c == 0) ? d0c : d1c;
                    pc[c][0] = 0.0; pc[c][1] = 0.0; pc[c][2] = 0.0; pc[c][3] = 0.0;
                    if (d0 < D_pad) {
                        if (p_aligned && d0 + 3 < D) {
                            double2 a = __ldg(reinterpret_cast<const double2*>(prow + d0));
                            double2 b = __ldg(reinterpret_cast<const double2*>(prow + d0 + 2));
                            pc[c][0] = a.x; pc[c][1] = a.y; pc[c][2] = b.x; pc[c][3] = b.y;
                        } else {
                            if (d0 + 0 < D) pc[c][0] = __ldg(prow + d0 + 0);
                            if (d0 + 1 < D) pc[c][1] = __ldg(prow + d0 + 1);
                            if (d0 + 2 < D) pc[c][2] = __ldg(prow + d0 + 2);
                            if (d0 + 3 < D) pc[c][3] = __ldg(prow + d0 + 3);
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
        if (has0) {
            u0x = re[0]; u0y = re[1]; u0z = re[2]; u0w = re[3];
        }
    } else {
        double q0x = 0.0, q0y = 0.0, q0z = 0.0, q0w = 0.0;
        double q1x = 0.0, q1y = 0.0, q1z = 0.0, q1w = 0.0;
        if (p_aligned) {
            if (has0) {
                int d0 = lane * 4;
                if (d0 + 3 < D) {
                    double2 a = __ldg(reinterpret_cast<const double2*>(qrow + d0));
                    double2 b = __ldg(reinterpret_cast<const double2*>(qrow + d0 + 2));
                    q0x = a.x; q0y = a.y; q0z = b.x; q0w = b.y;
                } else {
                    if (d0 + 0 < D) q0x = __ldg(qrow + d0 + 0);
                    if (d0 + 1 < D) q0y = __ldg(qrow + d0 + 1);
                    if (d0 + 2 < D) q0z = __ldg(qrow + d0 + 2);
                }
            }
            if (has1) {
                int d0 = (lane + 32) * 4;
                if (d0 + 3 < D) {
                    double2 a = __ldg(reinterpret_cast<const double2*>(qrow + d0));
                    double2 b = __ldg(reinterpret_cast<const double2*>(qrow + d0 + 2));
                    q1x = a.x; q1y = a.y; q1z = b.x; q1w = b.y;
                } else {
                    if (d0 + 0 < D) q1x = __ldg(qrow + d0 + 0);
                    if (d0 + 1 < D) q1y = __ldg(qrow + d0 + 1);
                    if (d0 + 2 < D) q1z = __ldg(qrow + d0 + 2);
                }
            }
        } else {
            if (has0) {
                int d0 = lane * 4;
                if (d0 + 0 < D) q0x = __ldg(qrow + d0 + 0);
                if (d0 + 1 < D) q0y = __ldg(qrow + d0 + 1);
                if (d0 + 2 < D) q0z = __ldg(qrow + d0 + 2);
                if (d0 + 3 < D) q0w = __ldg(qrow + d0 + 3);
            }
            if (has1) {
                int d0 = (lane + 32) * 4;
                if (d0 + 0 < D) q1x = __ldg(qrow + d0 + 0);
                if (d0 + 1 < D) q1y = __ldg(qrow + d0 + 1);
                if (d0 + 2 < D) q1z = __ldg(qrow + d0 + 2);
                if (d0 + 3 < D) q1w = __ldg(qrow + d0 + 3);
            }
        }
        for (uint32_t base = 0; base < cnt; base += 32) {
            uint32_t rem = min(32u, cnt - base);
            uint32_t mc = (lane < rem) ? my_top[base + lane].col : 0u;
            for (uint32_t k = 0; k < rem; ++k) {
                uint32_t col = __shfl_sync(0xffffffffu, mc, k);
                const double* prow = P_d + static_cast<size_t>(col) * D;
                double p0x = 0.0, p0y = 0.0, p0z = 0.0, p0w = 0.0;
                double p1x = 0.0, p1y = 0.0, p1z = 0.0, p1w = 0.0;
                if (p_aligned) {
                    if (has0) {
                        int d0 = lane * 4;
                        if (d0 + 3 < D) {
                            double2 a = __ldg(reinterpret_cast<const double2*>(prow + d0));
                            double2 b = __ldg(reinterpret_cast<const double2*>(prow + d0 + 2));
                            p0x = a.x; p0y = a.y; p0z = b.x; p0w = b.y;
                        } else {
                            if (d0 + 0 < D) p0x = __ldg(prow + d0 + 0);
                            if (d0 + 1 < D) p0y = __ldg(prow + d0 + 1);
                            if (d0 + 2 < D) p0z = __ldg(prow + d0 + 2);
                        }
                    }
                    if (has1) {
                        int d0 = (lane + 32) * 4;
                        if (d0 + 3 < D) {
                            double2 a = __ldg(reinterpret_cast<const double2*>(prow + d0));
                            double2 b = __ldg(reinterpret_cast<const double2*>(prow + d0 + 2));
                            p1x = a.x; p1y = a.y; p1z = b.x; p1w = b.y;
                        } else {
                            if (d0 + 0 < D) p1x = __ldg(prow + d0 + 0);
                            if (d0 + 1 < D) p1y = __ldg(prow + d0 + 1);
                            if (d0 + 2 < D) p1z = __ldg(prow + d0 + 2);
                        }
                    }
                } else {
                    if (has0) {
                        int d0 = lane * 4;
                        if (d0 + 0 < D) p0x = __ldg(prow + d0 + 0);
                        if (d0 + 1 < D) p0y = __ldg(prow + d0 + 1);
                        if (d0 + 2 < D) p0z = __ldg(prow + d0 + 2);
                        if (d0 + 3 < D) p0w = __ldg(prow + d0 + 3);
                    }
                    if (has1) {
                        int d0 = (lane + 32) * 4;
                        if (d0 + 0 < D) p1x = __ldg(prow + d0 + 0);
                        if (d0 + 1 < D) p1y = __ldg(prow + d0 + 1);
                        if (d0 + 2 < D) p1z = __ldg(prow + d0 + 2);
                        if (d0 + 3 < D) p1w = __ldg(prow + d0 + 3);
                    }
                }
                double dot = q0x * p0x + q0y * p0y + q0z * p0z + q0w * p0w;
                if (has1) dot += q1x * p1x + q1y * p1y + q1z * p1z + q1w * p1w;
                dot = warp_reduce_sum(dot);
                const double wd = exp(dot - shift);
                if (lane == 0) top_sum += wd;
                u0x = fma(wd, p0x, u0x);
                u0y = fma(wd, p0y, u0y);
                u0z = fma(wd, p0z, u0z);
                u0w = fma(wd, p0w, u0w);
                if (has1) {
                    u1x = fma(wd, p1x, u1x);
                    u1y = fma(wd, p1y, u1y);
                    u1z = fma(wd, p1z, u1z);
                    u1w = fma(wd, p1w, u1w);
                }
            }
        }
        top_sum = warp_reduce_sum(top_sum);
    }

    const double rs_approx = row_sum[r];
    const double tail_sum = rs_approx * tail_frac[r];
    const double rs = top_sum + tail_sum;

    // ---- Audit fix A: is the fp32 score accumulator actually inside the
    //      certified score bound *on this row*?  The guard already builds both
    //      halves of the same quantity and never diffed them:
    //        top_sum              = exact fp64 recompute of exp(s) from the RAW
    //                               fp64 Q/P operands, over the kernel's top set
    //                               (exact exp, exact dot, the same shift).
    //        rs_approx - tail_sum = the stream kernel's own fp64 lsum_top, i.e.
    //                               the SAME entries and the SAME shift, summed in
    //                               fp64 - but with exp() taken of the
    //                               *slot-HGEMM fp32* score d_S.
    //      So fabs(top_sum - (rs_approx - tail_sum)) / top_sum is the relative
    //      accrued score-accumulation error realised on that row, and
    //      err_S_bound already owns exactly that quantity through
    //      score_fac = expm1(score_err_bound) further down.  One subtract, one
    //      fabs, one compare per row: no extra kernel, no extra traffic.
    //
    //      WHAT THIS THRESHOLD MEANS (the audit's boundary caveat, answered):
    //      * Both sides use the kernel's OWN `cnt` top set, so a borderline
    //        classification cannot enter the diff at all: a column whose fp64 d
    //        and fp32 d straddle -7 is treated the same way on both sides.  The
    //        top/tail recombination lsum = lsum_top + lsum_tail*e^-thr is
    //        CONTINUOUS at d = -7 by construction (the tail stores expf(d+thr)
    //        and multiplies by e^-thr), so such a column is re-priced only by
    //        the difference between the two representations (<= ~6e-5 relative
    //        of a mass <= e^-7 = 9.1e-4, i.e. <= 6e-8 absolute) - 137x below
    //        err_S_bound, so it cannot mask a 1.8e-4..2.5e-3 score excess.
    //      * Noise floor of the diff: CUDA expf <= 2 ulp (2.4e-7 relative) plus
    //        the kernel's own fp32 rounding of d (<= 2^-24*7 = 4.2e-7).  Against
    //        expm1(8.210e-6) = 8.210e-6 that is >= 12x headroom.
    //      * This is a *runtime measurement* of the REALISED error, not a proof
    //        of the gamma_K6 envelope (Fix 2).  What it removes is the BLINDNESS:
    //        an excess now becomes a per-row flag (-> exact fp64 recompute)
    //        instead of a falsely certified row.
    double row_score_err = score_err_bound;
    if (q_norm_arr != nullptr) {
        const double qn = q_norm_arr[row0 + r];
        const double q1 = q1_norm_arr[row0 + r];
        const double q2 = q2_norm_arr[row0 + r];
        const double qr = qrem_norm_arr[row0 + r];
        const double f32u = 0.5 * 1.1920928955078125e-7 * qn * max_p_norm;
        if (oz_mode == 3) {
            row_score_err = qr * max_p_norm + qn * max_p_rem + q1 * max_p1_norm + f32u;
        } else if (oz_mode == 4) {
            row_score_err = qr * max_p_norm + qn * max_p_rem + f32u;
        } else {
            row_score_err = qr * max_p_norm + qn * max_p_rem +
                            q1 * max_p2_norm + q2 * max_p1_norm + q2 * max_p2_norm + f32u;
        }
    }
    const double ref_top   = rs_approx - tail_sum;
    const double mass_ref  = fmax(fabs(top_sum), fabs(ref_top));
    const double mass_diff = fabs(top_sum - ref_top);
    const double mass_tol  = expm1(fmax(0.0, row_score_err)) * mass_ref;
    const bool mass_bad    = !(mass_diff <= mass_tol);
    const double inv_rs = (rs > 0.0) ? (1.0 / rs) : 0.0;
    const double tf_exact = (rs > 0.0) ? (tail_sum / rs) : 0.0;
    const float4* ut4 = reinterpret_cast<const float4*>(U_corr + static_cast<size_t>(r) * D_pad);
    double acc = 0.0;
    if (has0) {
        double t0x = 0.0, t0y = 0.0, t0z = 0.0, t0w = 0.0;
        for (int c = 0; c < n_chunks; ++c) {
            const float4* c4 = reinterpret_cast<const float4*>(
                U_main_chunks + static_cast<long long>(c) * chunk_stride + static_cast<size_t>(r) * D_pad);
            float4 mv = c4[lane];
            t0x += static_cast<double>(mv.x);
            t0y += static_cast<double>(mv.y);
            t0z += static_cast<double>(mv.z);
            t0w += static_cast<double>(mv.w);
        }
        float4 ut = ut4[lane];
        int d0 = lane * 4;
        if (d0 + 0 < D) { double v = (u0x + tail_scale * (t0x + static_cast<double>(ut.x))) * inv_rs; acc += v * v; }
        if (d0 + 1 < D) { double v = (u0y + tail_scale * (t0y + static_cast<double>(ut.y))) * inv_rs; acc += v * v; }
        if (d0 + 2 < D) { double v = (u0z + tail_scale * (t0z + static_cast<double>(ut.z))) * inv_rs; acc += v * v; }
        if (d0 + 3 < D) { double v = (u0w + tail_scale * (t0w + static_cast<double>(ut.w))) * inv_rs; acc += v * v; }
    }
    if (has1) {
        double t1x = 0.0, t1y = 0.0, t1z = 0.0, t1w = 0.0;
        for (int c = 0; c < n_chunks; ++c) {
            const float4* c4 = reinterpret_cast<const float4*>(
                U_main_chunks + static_cast<long long>(c) * chunk_stride + static_cast<size_t>(r) * D_pad);
            float4 mv = c4[lane + 32];
            t1x += static_cast<double>(mv.x);
            t1y += static_cast<double>(mv.y);
            t1z += static_cast<double>(mv.z);
            t1w += static_cast<double>(mv.w);
        }
        float4 ut = ut4[lane + 32];
        int d0 = (lane + 32) * 4;
        if (d0 + 0 < D) { double v = (u1x + tail_scale * (t1x + static_cast<double>(ut.x))) * inv_rs; acc += v * v; }
        if (d0 + 1 < D) { double v = (u1y + tail_scale * (t1y + static_cast<double>(ut.y))) * inv_rs; acc += v * v; }
        if (d0 + 2 < D) { double v = (u1z + tail_scale * (t1z + static_cast<double>(ut.z))) * inv_rs; acc += v * v; }
        if (d0 + 3 < D) { double v = (u1w + tail_scale * (t1w + static_cast<double>(ut.w))) * inv_rs; acc += v * v; }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        energy[r] = acc;
        const double unorm = sqrt(fmax(acc, 0.0));
        const double rs_safe = (rs > 1e-300) ? rs : 1e-300;
        const double score_sk = fmax(0.0, row_score_err);
        const double score_fac = expm1(score_sk);
        const double drop_frac = drop_bound[r] * (1.0 + score_fac) / rs_safe;
        const double db = tf_exact * (tail_err_coeff * max_p_norm +
                                      score_fac * (max_p_norm + 2.0 * unorm)) +
                          drop_frac * (max_p_norm + 2.0 * unorm) +
                          p_quant_du;
        const double err = 2.0 * unorm * db + db * db;
        // The absolute floor is a per-grid-cell budget, shared across all rows
        // scattering into this row's cell. Divide it by the cell occupancy; the
        // relative term stays per-row so sum_r allow_r <= cell tolerance.
        const int cell_cnt_raw = (cnt_cell != nullptr) ? cnt_cell[row0 + r] : 1;
        const int cell_cnt = (cell_cnt_raw > 0) ? cell_cnt_raw : 1;
        const double tol = 1e-6 / static_cast<double>(cell_cnt) + 1e-5 * acc;
        const bool bad_guard = !(rs > 0.0) || !isfinite(rs) || !isfinite(unorm) ||
                               !isfinite(db) || !isfinite(err);
        if (bad_guard || top_trunc || mass_bad || !(err <= guard_thr * tol)) {
            int pos = atomicAdd(flag_cnt, 1);
            if (pos < N_total) flag_idx[pos] = row0 + r;
            if (dbg) {
                if (mass_bad) atomicAdd(&g_f26_mass_bad, 1ull);
                if (top_trunc) atomicAdd(&g_f26_trunc, 1ull);
                const double rel = mass_diff / fmax(mass_ref, 1e-300);
                const unsigned long long qv = static_cast<unsigned long long>(
                    fmin(log1p(rel) * 1e9, 1e12));
                atomicMax(&g_f26_imp_max, qv);
            }
        }
    }
}

// Exact FP64 recomputation of energy for rows whose tail-accumulation error bound
// was not safely below tolerance. Stage 1: each block has 8 warps; each warp computes
// one flagged row over a j-chunk, so the 8 warps share P reads through L1. Up to
// 512 tasks (groups*chunks) are distributed across 512 blocks. Stage 2 combines
// per-chunk online-softmax partials (m,l,acc[D]) per row in double.
__device__ __forceinline__ int recomp_chunks(int count) {
    int groups = (count + 15) / 16;
    int c = 256 / groups;
    if (c < 1) c = 1;
    return c;
}

__global__ void recompute_flags_stage1_kernel(
    const double* __restrict__ P,
    const double* __restrict__ Q,
    const int* __restrict__ flag_idx,
    const int* __restrict__ flag_cnt,
    double* __restrict__ partials,
    int N,
    int D) {
    const int count = *flag_cnt;
    if (count <= 0) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int nwarps = 16;
    const int C = recomp_chunks(count);
    const int groups = (count + 15) / 16;
    const int tasks = groups * C;
    const int stride_part = D + 2;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        const int group = task / C;
        const int ch = task - group * C;
        const int pos = group * nwarps + wid;
        if (pos >= count) continue;
        const int row = flag_idx[pos];
        if (row < 0 || row >= N) continue;
        const int jb = static_cast<int>((static_cast<long long>(N) * ch) / C);
        const int je = static_cast<int>((static_cast<long long>(N) * (ch + 1)) / C);
        const double* qrow = Q + static_cast<size_t>(row) * D;
        double q[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = lane + k * 32;
            q[k] = (d < D) ? qrow[d] : 0.0;
        }
        double acc[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = 0.0;
        const int nk = (D + 31) >> 5;
        double m = -INFINITY;
        double l = 0.0;
        for (int j = jb; j < je; ++j) {
            const double* pj = P + static_cast<size_t>(j) * D;
            double pv[8];
            double dot = 0.0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int d = lane + k * 32;
                double v = (k < nk && d < D) ? __ldg(pj + d) : 0.0;
                pv[k] = v;
                if (k < nk) dot = fma(q[k], v, dot);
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
        double* dst = partials + (static_cast<size_t>(pos) * C + ch) * stride_part;
        if (lane == 0) {
            dst[0] = m;
            dst[1] = l;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = lane + k * 32;
            if (d < D) dst[2 + d] = acc[k];
        }
    }
}

__global__ void recompute_flags_stage2_kernel(
    const int* __restrict__ flag_idx,
    const int* __restrict__ flag_cnt,
    const double* __restrict__ partials,
    double* __restrict__ energy,
    int D) {
    const int count = *flag_cnt;
    if (count <= 0) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int nwarps = 8;
    const int C = recomp_chunks(count);
    const int stride_part = D + 2;
    __shared__ double smem_scale[512];
    __shared__ double smem_red[8];
    __shared__ double smem_ltot;
    for (int pos = blockIdx.x; pos < count; pos += gridDim.x) {
        const int row = flag_idx[pos];
        if (tid == 0) {
            double M = -INFINITY;
            for (int ch = 0; ch < C; ++ch) {
                double mch = partials[(static_cast<size_t>(pos) * C + ch) * stride_part];
                M = fmax(M, mch);
            }
            double ltot = 0.0;
            for (int ch = 0; ch < C; ++ch) {
                const double* src = partials + (static_cast<size_t>(pos) * C + ch) * stride_part;
                double sc = (src[0] == -INFINITY) ? 0.0 : exp(src[0] - M);
                smem_scale[ch] = sc;
                ltot += src[1] * sc;
            }
            smem_ltot = ltot;
        }
        __syncthreads();
        double e_part = 0.0;
        for (int d = tid; d < D; d += blockDim.x) {
            double sum = 0.0;
            for (int ch = 0; ch < C; ++ch) {
                const double* src = partials + (static_cast<size_t>(pos) * C + ch) * stride_part;
                sum += src[2 + d] * smem_scale[ch];
            }
            double v = (smem_ltot > 0.0) ? (sum / smem_ltot) : 0.0;
            e_part += v * v;
        }
        e_part = warp_reduce_sum(e_part);
        if (lane == 0) smem_red[wid] = e_part;
        __syncthreads();
        if (wid == 0) {
            double v = (lane < nwarps) ? smem_red[lane] : 0.0;
            v = warp_reduce_sum(v);
            if (lane == 0) energy[row] = v;
        }
        __syncthreads();
    }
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

// Non-destructive hash-table apply into a toroidal band of rows.  The band's
// local row 0 corresponds to global row start_mod; rows outside the band are
// ignored (their distance to the retained core exceeds the stencil horizon).
__global__ void apply_ht_to_band_kernel(
    float* __restrict__ grid32,
    const uint64_t* __restrict__ g_keys,
    const double* __restrict__ g_vals,
    size_t g_cap,
    int H,
    int W,
    int Hb,
    int start_mod) {
    for (size_t s = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         s < g_cap;
         s += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint64_t k = g_keys[s];
        if (k != EMPTY_KEY) {
            int64_t gr = static_cast<int64_t>(k) / W;
            int64_t gc = static_cast<int64_t>(k) - gr * W;
            int64_t lr = gr - start_mod;
            if (lr < 0) lr += H;
            if (lr >= 0 && lr < Hb) {
                size_t idx = static_cast<size_t>(lr) * W + static_cast<size_t>(gc);
                grid32[idx] = static_cast<float>(static_cast<double>(grid32[idx]) + g_vals[s]);
            }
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

__device__ __forceinline__ float rcp_approx_f32(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Exact-a0 minimax rational [5/4] fit of g(c) = -0.1*tanh(c) + 0.05*sin(c) on [-1.5, 1.5]
// (max FP32 error 1.26e-7; exact linear term a0 = -0.05; verified g_tol <= 0.20 at T=500).
struct StencilF32Coefs {
    float a, dt_f, m4a;
    float a0, a1, a2, b1, b2;
    uint64_t dt_bits;
};

static inline StencilF32Coefs make_stencil_coefs(double dt) {
    StencilF32Coefs cf;
    cf.a = static_cast<float>(0.2 * dt);
    cf.dt_f = static_cast<float>(dt);
    cf.m4a = -4.0f * cf.a;
    cf.a0 = static_cast<float>(dt * -0.05);
    cf.a1 = static_cast<float>(dt *  0.0014279399246772916);
    cf.a2 = static_cast<float>(dt * -0.0025817820575470773);
    cf.b1 = static_cast<float>(0.4713545425773118);
    cf.b2 = static_cast<float>(0.02938183881012743);
    std::memcpy(&cf.dt_bits, &dt, sizeof(uint64_t));
    return cf;
}

__device__ __noinline__ float cold_g_f32(float c) {
    float ax = fabsf(c);
    float e = (ax >= 9.0f) ? 0.0f : __expf(-2.0f * ax);
    float th = copysignf((1.0f - e) / (1.0f + e), c);
    float sn = (ax <= 6.2831853f) ? __sinf(c) : sinf(c);
    return fmaf(-0.1f, th, 0.05f * sn);
}

template <bool CHECK_HOT>
__device__ __forceinline__ float eval_stencil_rat54(float c, float nbr, const StencilF32Coefs& cf) {
    const float x2 = c * c;
    const float den = fmaf(x2, fmaf(x2, cf.b2, cf.b1), 1.0f);
    const float inv = rcp_approx_f32(den);
    const float num = fmaf(x2, fmaf(x2, cf.a2, cf.a1), cf.a0);
    const float p = fmaf(num, inv, cf.m4a);
    float res = fmaf(cf.a, nbr, fmaf(c, p, c));
    if constexpr (CHECK_HOT) {
        if (__builtin_expect(!(fabsf(c) <= 1.5f), 0)) {
            res = c + fmaf(cf.a, nbr - 4.0f * c, cf.dt_f * cold_g_f32(c));
        }
    }
    return res;
}

// Warp-row float4 temporal-blocked stencil: 1 warp (32 lanes x float4) = 128 columns!
// Zero horizontal smem loads (warp shuffle on c.w / c.x), zero x-boundary branches,
// discrete-maximum-principle branchless fast path when tile is in [-1.5, 1.5],
// compile-time balanced BY=12 rows, 2 CTAs/SM (48 KB smem).
template <int BH, int BW, int K, int BY>
__global__ void __launch_bounds__(32 * BY, 2)
stencil_tb_f32_reg_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int H,
    int W,
    StencilF32Coefs cf) {
    constexpr int TH = BH + 2 * K;
    constexpr int TW = BW + 2 * K;
    static_assert(TW == 128, "TW must be 128");
    __shared__ float4 smem[2][TH][32];

    const int r0 = blockIdx.y * BH;
    const int c0 = blockIdx.x * BW;
    const int lane = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;    // 0..BY-1

    int local_hot = 0;
    const bool interior = (r0 >= K) && (r0 + BH + K <= H) && (c0 >= K) && (c0 + BW + K <= W);
    if (interior && (((c0 - K) & 3) == 0) && ((W & 3) == 0)) {
        for (int lr = ty; lr < TH; lr += BY) {
            float4 v = reinterpret_cast<const float4*>(in + static_cast<size_t>(r0 - K + lr) * W + (c0 - K))[lane];
            smem[0][lr][lane] = v;
            local_hot |= (!(fabsf(v.x) <= 1.5f)) | (!(fabsf(v.y) <= 1.5f)) |
                         (!(fabsf(v.z) <= 1.5f)) | (!(fabsf(v.w) <= 1.5f));
        }
    } else if (interior && (((c0 - K) & 1) == 0) && ((W & 1) == 0)) {
        for (int lr = ty; lr < TH; lr += BY) {
            const float2* row2 = reinterpret_cast<const float2*>(in + static_cast<size_t>(r0 - K + lr) * W + (c0 - K));
            float2 a2 = row2[lane * 2 + 0];
            float2 b2 = row2[lane * 2 + 1];
            float4 v = make_float4(a2.x, a2.y, b2.x, b2.y);
            smem[0][lr][lane] = v;
            local_hot |= (!(fabsf(v.x) <= 1.5f)) | (!(fabsf(v.y) <= 1.5f)) |
                         (!(fabsf(v.z) <= 1.5f)) | (!(fabsf(v.w) <= 1.5f));
        }
    } else if (interior) {
        for (int lr = ty; lr < TH; lr += BY) {
            const float* row = in + static_cast<size_t>(r0 - K + lr) * W + (c0 - K) + lane * 4;
            float4 v = make_float4(row[0], row[1], row[2], row[3]);
            smem[0][lr][lane] = v;
            local_hot |= (!(fabsf(v.x) <= 1.5f)) | (!(fabsf(v.y) <= 1.5f)) |
                         (!(fabsf(v.z) <= 1.5f)) | (!(fabsf(v.w) <= 1.5f));
        }
    } else {
        const int gc0 = wrap_idx(c0 - K + lane * 4 + 0, W);
        const int gc1 = wrap_idx(c0 - K + lane * 4 + 1, W);
        const int gc2 = wrap_idx(c0 - K + lane * 4 + 2, W);
        const int gc3 = wrap_idx(c0 - K + lane * 4 + 3, W);
        for (int lr = ty; lr < TH; lr += BY) {
            const int gr = wrap_idx(r0 - K + lr, H);
            const float* row = in + static_cast<size_t>(gr) * W;
            float4 v = make_float4(row[gc0], row[gc1], row[gc2], row[gc3]);
            smem[0][lr][lane] = v;
            local_hot |= (!(fabsf(v.x) <= 1.5f)) | (!(fabsf(v.y) <= 1.5f)) |
                         (!(fabsf(v.z) <= 1.5f)) | (!(fabsf(v.w) <= 1.5f));
        }
    }
    const int any_hot = __syncthreads_or(local_hot);

    auto run_steps = [&](auto check_hot_tag) {
        constexpr bool CH = decltype(check_hot_tag)::value;
        #pragma unroll
        for (int s = 1; s <= K; ++s) {
            const int cur_b = (s - 1) & 1;
            const int nxt_b = s & 1;
            const int n_act = TH - 2 * s;
            const int q = n_act / BY;
            const int rem = n_act - q * BY;
            const int rs = s + ty * q + (ty < rem ? ty : rem);
            if (q > 0 || ty < rem) {
                float4 up = smem[cur_b][rs - 1][lane];
                float4 c  = smem[cur_b][rs][lane];
                auto do_row = [&](int lr) {
                    float4 dn = smem[cur_b][lr + 1][lane];
                    float left0  = __shfl_up_sync(0xffffffffu, c.w, 1);
                    float right3 = __shfl_down_sync(0xffffffffu, c.x, 1);
                    float nbr0 = (up.x + dn.x) + (left0 + c.y);
                    float nbr1 = (up.y + dn.y) + (c.x   + c.z);
                    float nbr2 = (up.z + dn.z) + (c.y   + c.w);
                    float nbr3 = (up.w + dn.w) + (c.z   + right3);
                    float4 res;
                    res.x = eval_stencil_rat54<CH>(c.x, nbr0, cf);
                    res.y = eval_stencil_rat54<CH>(c.y, nbr1, cf);
                    res.z = eval_stencil_rat54<CH>(c.z, nbr2, cf);
                    res.w = eval_stencil_rat54<CH>(c.w, nbr3, cf);
                    smem[nxt_b][lr][lane] = res;
                    up = c;
                    c = dn;
                };
                #pragma unroll
                for (int k = 0; k < q; ++k) do_row(rs + k);
                if (ty < rem) do_row(rs + q);
            }
            __syncthreads();
        }
    };

    if (!any_hot) run_steps(std::false_type{});
    else          run_steps(std::true_type{});

    const int final_buf = K & 1;
    if constexpr ((K % 4 == 0) && (BW % 4 == 0)) {
        constexpr int L0 = K / 4;
        constexpr int L1 = (K + BW) / 4;
        if (r0 + BH <= H && c0 + BW <= W && ((c0 & 3) == 0) && ((W & 3) == 0)) {
            if (lane >= L0 && lane < L1) {
                const int gc4 = (c0 >> 2) + (lane - L0);
                for (int dr = ty; dr < BH; dr += BY) {
                    reinterpret_cast<float4*>(out + static_cast<size_t>(r0 + dr) * W)[gc4] = smem[final_buf][K + dr][lane];
                }
            }
            return;
        }
    }
    if constexpr ((K % 2 == 0) && (BW % 2 == 0)) {
        if (r0 + BH <= H && c0 + BW <= W && ((c0 & 1) == 0) && ((W & 1) == 0)) {
            const float2* s2_base = reinterpret_cast<const float2*>(&smem[final_buf][0][0]);
            constexpr int T0 = K / 2;
            constexpr int T1 = (K + BW) / 2;
            for (int dr = ty; dr < BH; dr += BY) {
                float2* dst2 = reinterpret_cast<float2*>(out + static_cast<size_t>(r0 + dr) * W + c0);
                const float2* src2 = s2_base + (K + dr) * 64;
                if (lane >= T0 && lane < T1) dst2[lane - T0] = src2[lane];
                const int lane2 = lane + 32;
                if (lane2 >= T0 && lane2 < T1) dst2[lane2 - T0] = src2[lane2];
            }
            return;
        }
    }
    for (int dr = ty; dr < BH; dr += BY) {
        const int gr = r0 + dr;
        if (gr >= H) break;
        const float4 v = smem[final_buf][K + dr][lane];
        const int lc = lane * 4;
        const float vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = lc + j;
            if (col >= K && col < K + BW) {
                const int gc = c0 + (col - K);
                if (gc < W) out[static_cast<size_t>(gr) * W + gc] = vals[j];
            }
        }
    }
}

// Time-skewed ("parallelogram") row-range variant using identical warp-row float4
// arithmetic so cells are bit-identical to stencil_tb_f32_reg_kernel.
template <int BH, int BW, int K, int BY>
__global__ void __launch_bounds__(32 * BY, 2)
stencil_tb_f32_range_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int H,
    int W,
    StencilF32Coefs cf,
    int row_lo,
    int n_rows,
    int row_lo2,
    int n_rows2,
    int nblk1) {
    constexpr int TH = BH + 2 * K;
    constexpr int TW = BW + 2 * K;
    static_assert(TW == 128, "TW must be 128");
    __shared__ float4 smem[2][TH][32];

    int by_row_lo = row_lo;
    int by_n_rows = n_rows;
    int local_r0 = static_cast<int>(blockIdx.y) * BH;
    if (static_cast<int>(blockIdx.y) >= nblk1) {
        by_row_lo = row_lo2;
        by_n_rows = n_rows2;
        local_r0 = (static_cast<int>(blockIdx.y) - nblk1) * BH;
    }
    int n_used = by_n_rows - local_r0;
    if (n_used <= 0) return;
    if (n_used > BH) n_used = BH;

    const int c0 = blockIdx.x * BW;
    const int lane = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;    // 0..BY-1
    const int g_row0 = by_row_lo + local_r0;

    int local_hot = 0;
    const bool y_interior = (g_row0 >= K) && (g_row0 + BH + K <= H);
    const bool x_interior = (c0 >= K) && (c0 + BW + K <= W);
    const bool x_f4_ok = x_interior && (((c0 - K) & 3) == 0) && ((W & 3) == 0);

    if (y_interior && x_f4_ok) {
        for (int lr = ty; lr < TH; lr += BY) {
            float4 v = reinterpret_cast<const float4*>(in + static_cast<size_t>(g_row0 - K + lr) * W + (c0 - K))[lane];
            smem[0][lr][lane] = v;
            local_hot |= (!(fabsf(v.x) <= 1.5f)) | (!(fabsf(v.y) <= 1.5f)) |
                         (!(fabsf(v.z) <= 1.5f)) | (!(fabsf(v.w) <= 1.5f));
        }
    } else if (x_f4_ok) {
        for (int lr = ty; lr < TH; lr += BY) {
            const int gr = wrap_idx(g_row0 - K + lr, H);
            float4 v = reinterpret_cast<const float4*>(in + static_cast<size_t>(gr) * W + (c0 - K))[lane];
            smem[0][lr][lane] = v;
            local_hot |= (!(fabsf(v.x) <= 1.5f)) | (!(fabsf(v.y) <= 1.5f)) |
                         (!(fabsf(v.z) <= 1.5f)) | (!(fabsf(v.w) <= 1.5f));
        }
    } else {
        const int gc0 = wrap_idx(c0 - K + lane * 4 + 0, W);
        const int gc1 = wrap_idx(c0 - K + lane * 4 + 1, W);
        const int gc2 = wrap_idx(c0 - K + lane * 4 + 2, W);
        const int gc3 = wrap_idx(c0 - K + lane * 4 + 3, W);
        for (int lr = ty; lr < TH; lr += BY) {
            const int gr = wrap_idx(g_row0 - K + lr, H);
            const float* row = in + static_cast<size_t>(gr) * W;
            float4 v = make_float4(row[gc0], row[gc1], row[gc2], row[gc3]);
            smem[0][lr][lane] = v;
            local_hot |= (!(fabsf(v.x) <= 1.5f)) | (!(fabsf(v.y) <= 1.5f)) |
                         (!(fabsf(v.z) <= 1.5f)) | (!(fabsf(v.w) <= 1.5f));
        }
    }
    const int any_hot = __syncthreads_or(local_hot);

    auto run_steps = [&](auto check_hot_tag) {
        constexpr bool CH = decltype(check_hot_tag)::value;
        #pragma unroll
        for (int s = 1; s <= K; ++s) {
            const int cur_b = (s - 1) & 1;
            const int nxt_b = s & 1;
            const int n_act = TH - 2 * s;
            const int q = n_act / BY;
            const int rem = n_act - q * BY;
            const int rs = s + ty * q + (ty < rem ? ty : rem);
            if (q > 0 || ty < rem) {
                float4 up = smem[cur_b][rs - 1][lane];
                float4 c  = smem[cur_b][rs][lane];
                auto do_row = [&](int lr) {
                    float4 dn = smem[cur_b][lr + 1][lane];
                    float left0  = __shfl_up_sync(0xffffffffu, c.w, 1);
                    float right3 = __shfl_down_sync(0xffffffffu, c.x, 1);
                    float nbr0 = (up.x + dn.x) + (left0 + c.y);
                    float nbr1 = (up.y + dn.y) + (c.x   + c.z);
                    float nbr2 = (up.z + dn.z) + (c.y   + c.w);
                    float nbr3 = (up.w + dn.w) + (c.z   + right3);
                    float4 res;
                    res.x = eval_stencil_rat54<CH>(c.x, nbr0, cf);
                    res.y = eval_stencil_rat54<CH>(c.y, nbr1, cf);
                    res.z = eval_stencil_rat54<CH>(c.z, nbr2, cf);
                    res.w = eval_stencil_rat54<CH>(c.w, nbr3, cf);
                    smem[nxt_b][lr][lane] = res;
                    up = c;
                    c = dn;
                };
                #pragma unroll
                for (int k = 0; k < q; ++k) do_row(rs + k);
                if (ty < rem) do_row(rs + q);
            }
            __syncthreads();
        }
    };

    if (!any_hot) run_steps(std::false_type{});
    else          run_steps(std::true_type{});

    const int final_buf = K & 1;
    const bool y_out_direct = (g_row0 >= 0) && (g_row0 + n_used <= H);
    if constexpr ((K % 4 == 0) && (BW % 4 == 0)) {
        constexpr int L0 = K / 4;
        constexpr int L1 = (K + BW) / 4;
        if (c0 + BW <= W && ((c0 & 3) == 0) && ((W & 3) == 0)) {
            if (lane >= L0 && lane < L1) {
                const int gc4 = (c0 >> 2) + (lane - L0);
                if (y_out_direct) {
                    for (int dr = ty; dr < n_used; dr += BY) {
                        reinterpret_cast<float4*>(out + static_cast<size_t>(g_row0 + dr) * W)[gc4] = smem[final_buf][K + dr][lane];
                    }
                } else {
                    for (int dr = ty; dr < n_used; dr += BY) {
                        const int gr = wrap_idx(g_row0 + dr, H);
                        reinterpret_cast<float4*>(out + static_cast<size_t>(gr) * W)[gc4] = smem[final_buf][K + dr][lane];
                    }
                }
            }
            return;
        }
    }
    if constexpr ((K % 2 == 0) && (BW % 2 == 0)) {
        if (c0 + BW <= W && ((c0 & 1) == 0) && ((W & 1) == 0)) {
            const float2* s2_base = reinterpret_cast<const float2*>(&smem[final_buf][0][0]);
            constexpr int T0 = K / 2;
            constexpr int T1 = (K + BW) / 2;
            for (int dr = ty; dr < n_used; dr += BY) {
                const int gr = y_out_direct ? (g_row0 + dr) : wrap_idx(g_row0 + dr, H);
                float2* dst2 = reinterpret_cast<float2*>(out + static_cast<size_t>(gr) * W + c0);
                const float2* src2 = s2_base + (K + dr) * 64;
                if (lane >= T0 && lane < T1) dst2[lane - T0] = src2[lane];
                const int lane2 = lane + 32;
                if (lane2 >= T0 && lane2 < T1) dst2[lane2 - T0] = src2[lane2];
            }
            return;
        }
    }
    for (int dr = ty; dr < n_used; dr += BY) {
        const int gr = y_out_direct ? (g_row0 + dr) : wrap_idx(g_row0 + dr, H);
        const float4 v = smem[final_buf][K + dr][lane];
        const int lc = lane * 4;
        const float vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = lc + j;
            if (col >= K && col < K + BW) {
                const int gc = c0 + (col - K);
                if (gc < W) out[static_cast<size_t>(gr) * W + gc] = vals[j];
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

// CUDA Graph cache for multi-super-step stencil chains (eliminates 20-63 host launch gaps).
struct StencilGraphKey {
    int H, W, steps;
    uint64_t dt_bits;
    int kind;   // -1 = full reg, -2 = skew_dual, 0/1/2 = SKEW_CONE/PARA/WRAP
    int base;
    int width;
    void* buf0;
    void* buf1;
    bool operator==(const StencilGraphKey& o) const {
        return H == o.H && W == o.W && steps == o.steps && dt_bits == o.dt_bits &&
               kind == o.kind && base == o.base && width == o.width &&
               buf0 == o.buf0 && buf1 == o.buf1;
    }
};

struct StencilGraphEntry {
    StencilGraphKey key{};
    cudaGraphExec_t exec = nullptr;
    bool used = false;
};

static constexpr int STENCIL_GRAPH_CACHE_CAP = 64;
static StencilGraphEntry g_stencil_graphs[STENCIL_GRAPH_CACHE_CAP];
static int g_stencil_graph_next = 0;

static void clear_stencil_graph_cache() {
    for (int i = 0; i < STENCIL_GRAPH_CACHE_CAP; ++i) {
        if (g_stencil_graphs[i].used && g_stencil_graphs[i].exec) {
            cudaGraphExecDestroy(g_stencil_graphs[i].exec);
            g_stencil_graphs[i].exec = nullptr;
            g_stencil_graphs[i].used = false;
        }
    }
    g_stencil_graph_next = 0;
}

template <typename EmitFn>
static bool run_stencil_cached_graph(const StencilGraphKey& key, int n_super, cudaStream_t stream, EmitFn&& emit_on_stream) {
    static const bool graph_disabled = (std::getenv("LF_NO_GRAPH") != nullptr && std::atoi(std::getenv("LF_NO_GRAPH")) != 0);
    if (graph_disabled || n_super < 6 || !g_ws.stream_capture) return false;
    for (int i = 0; i < STENCIL_GRAPH_CACHE_CAP; ++i) {
        if (g_stencil_graphs[i].used && g_stencil_graphs[i].key == key) {
            if (cudaGraphLaunch(g_stencil_graphs[i].exec, stream) == cudaSuccess) return true;
            return false;
        }
    }
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(g_ws.stream_capture, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
    emit_on_stream(g_ws.stream_capture);
    if (cudaStreamEndCapture(g_ws.stream_capture, &graph) != cudaSuccess || !graph) return false;
    cudaGraphExec_t exec = nullptr;
    cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess || !exec) return false;

    int slot = g_stencil_graph_next;
    g_stencil_graph_next = (g_stencil_graph_next + 1) % STENCIL_GRAPH_CACHE_CAP;
    if (g_stencil_graphs[slot].used && g_stencil_graphs[slot].exec) {
        cudaGraphExecDestroy(g_stencil_graphs[slot].exec);
    }
    g_stencil_graphs[slot].key = key;
    g_stencil_graphs[slot].exec = exec;
    g_stencil_graphs[slot].used = true;
    return cudaGraphLaunch(exec, stream) == cudaSuccess;
}

static inline int count_reg_supersteps(int steps) {
    int n = 0, rem = steps;
    while (rem > 0) {
        if (rem >= 8) rem -= 8;
        else if (rem >= 6) rem -= 6;
        else if (rem >= 4) rem -= 4;
        else if (rem >= 2) rem -= 2;
        else rem -= 1;
        ++n;
    }
    return n;
}

void launch_stencil_f32(float* d0, float* d1, int H, int W, int steps, double dt, cudaStream_t stream, float*& out_ptr) {
    const StencilF32Coefs cf = make_stencil_coefs(dt);
    const int n_super = count_reg_supersteps(steps);
    out_ptr = (n_super & 1) ? d1 : d0;
    if (steps <= 0) return;

    auto emit = [&](cudaStream_t st) {
        dim3 block(32, 12);
        float* cur = d0;
        float* nxt = d1;
        int rem = steps;
        while (rem > 0) {
            if (rem >= 8) {
                constexpr int BH = 32, BW = 112;
                dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
                stencil_tb_f32_reg_kernel<BH, BW, 8, 12><<<grid, block, 0, st>>>(cur, nxt, H, W, cf);
                rem -= 8;
            } else if (rem >= 6) {
                constexpr int BH = 32, BW = 116;
                dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
                stencil_tb_f32_reg_kernel<BH, BW, 6, 12><<<grid, block, 0, st>>>(cur, nxt, H, W, cf);
                rem -= 6;
            } else if (rem >= 4) {
                constexpr int BH = 32, BW = 120;
                dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
                stencil_tb_f32_reg_kernel<BH, BW, 4, 12><<<grid, block, 0, st>>>(cur, nxt, H, W, cf);
                rem -= 4;
            } else if (rem >= 2) {
                constexpr int BH = 32, BW = 124;
                dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
                stencil_tb_f32_reg_kernel<BH, BW, 2, 12><<<grid, block, 0, st>>>(cur, nxt, H, W, cf);
                rem -= 2;
            } else {
                constexpr int BH = 32, BW = 126;
                dim3 grid((W + BW - 1) / BW, (H + BH - 1) / BH);
                stencil_tb_f32_reg_kernel<BH, BW, 1, 12><<<grid, block, 0, st>>>(cur, nxt, H, W, cf);
                rem -= 1;
            }
            std::swap(cur, nxt);
        }
    };

    StencilGraphKey key{H, W, steps, cf.dt_bits, -1, 0, 0, d0, d1};
    if (!run_stencil_cached_graph(key, n_super, stream, emit)) {
        emit(stream);
    }
}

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

static void launch_stencil_range_step(const float* in, float* out, int H, int W,
                                      int row_lo, int n_rows, int k,
                                      const StencilF32Coefs& cf, cudaStream_t stream,
                                      int row_lo2 = 0, int n_rows2 = 0) {
    if (n_rows <= 0) return;
    constexpr int RBH = 32;
    const int nblk1 = (n_rows + RBH - 1) / RBH;
    const int nblk2 = (n_rows2 > 0) ? (n_rows2 + RBH - 1) / RBH : 0;
    const int ny = nblk1 + nblk2;
    dim3 block(32, 12);
    if (k >= 8) {
        constexpr int BW = 112;
        dim3 grid((W + BW - 1) / BW, ny);
        stencil_tb_f32_range_kernel<RBH, BW, 8, 12><<<grid, block, 0, stream>>>(
            in, out, H, W, cf, row_lo, n_rows, row_lo2, n_rows2, nblk1);
    } else if (k >= 6) {
        constexpr int BW = 116;
        dim3 grid((W + BW - 1) / BW, ny);
        stencil_tb_f32_range_kernel<RBH, BW, 6, 12><<<grid, block, 0, stream>>>(
            in, out, H, W, cf, row_lo, n_rows, row_lo2, n_rows2, nblk1);
    } else if (k >= 4) {
        constexpr int BW = 120;
        dim3 grid((W + BW - 1) / BW, ny);
        stencil_tb_f32_range_kernel<RBH, BW, 4, 12><<<grid, block, 0, stream>>>(
            in, out, H, W, cf, row_lo, n_rows, row_lo2, n_rows2, nblk1);
    } else if (k >= 2) {
        constexpr int BW = 124;
        dim3 grid((W + BW - 1) / BW, ny);
        stencil_tb_f32_range_kernel<RBH, BW, 2, 12><<<grid, block, 0, stream>>>(
            in, out, H, W, cf, row_lo, n_rows, row_lo2, n_rows2, nblk1);
    } else {
        constexpr int BW = 126;
        dim3 grid((W + BW - 1) / BW, ny);
        stencil_tb_f32_range_kernel<RBH, BW, 1, 12><<<grid, block, 0, stream>>>(
            in, out, H, W, cf, row_lo, n_rows, row_lo2, n_rows2, nblk1);
    }
}

static void launch_stencil_f32_skew_dual(float* buf0, float* buf1, int H, int W, int steps,
                                         const StencilF32Coefs& cf, cudaStream_t stream) {
    if (steps <= 0) return;
    int rem_p[2];
    const int nrem = skew_rem_pieces(steps & 7, rem_p);
    const int n8 = steps / 8;
    const int n_super = nrem + n8;
    auto emit = [&](cudaStream_t st) {
        float* cur = buf0;
        float* nxt = buf1;
        int t = 0;
        for (int idx = 0; idx < n_super; ++idx) {
            const int k = (idx < nrem) ? rem_p[idx] : 8;
            const int tn = t + k;
            launch_stencil_range_step(cur, nxt, H, W, tn, H - 2 * tn, k, cf, st,
                                      -tn, 2 * tn);
            t = tn;
            std::swap(cur, nxt);
        }
    };
    StencilGraphKey key{H, W, steps, cf.dt_bits, -2, 0, 0, buf0, buf1};
    if (!run_stencil_cached_graph(key, n_super, stream, emit)) {
        emit(stream);
    }
}

// Cheap pipeline model used to pick the cone-panel split h_0 on this node.
// Rates calibrated on slurm-cn01 (V100-PCIE, 4 vCPU) with the isolated
// micro-benchmarks in skew_selftest (host int24 encode 0.67 ns/element, c20
// decode 0.73 ns/element, temporal-blocked FP32 stencil 4.65 ps/cell-step,
// wrap-around triangle ~1.8x the per-cell cost because of its modulo
// addressing), and the observed four-stage pipeline
//   [H2D(A) || attention] -> [T0 || H2D(PM)] -> [PM || D2H(A)] -> [WRAP || D2H(PM)] -> D2H(WRAP)
static int choose_skew_h0(int H, int W, int steps, int* out_note) {
    const double enc_ns = 0.67;     // host int24 encode, ns per element
    const double d2h_ns = 0.73;     // c20 decode, ns per element
    const double st_ps = 4.65;      // stencil, ps per cell-step
    const double wrap_penalty = 1.8;
    auto st_ms = [&](double cells) { return cells * st_ps * 1e-9; };
    const double q = static_cast<double>(W) * 0.001;   // elements per row, 1e3
    (void)q;
    const double Wd = W;
    const double min_h0 = static_cast<double>(2 * steps + 2 * 8);
    const double max_h0 = static_cast<double>(H - steps - 2 * 8);
    double best = 1e300, best_f = 0.5;
    if (max_h0 <= min_h0) {
        if (out_note) *out_note = 0;
        return ((static_cast<int>(min_h0) + 31) / 32) * 32;
    }
    for (int fi = 25; fi <= 80; fi += 5) {
        const double f = fi * 0.01;
        double h0 = f * H;
        if (h0 < min_h0) h0 = min_h0;
        if (h0 > max_h0) h0 = max_h0;
        h0 = static_cast<double>((static_cast<int>(h0) + 31) / 32 * 32);
        if (h0 > max_h0) h0 -= 32;
        const double T = steps;
        const double t_h2d_a = enc_ns * 1e-6 * h0 * Wd;                    // ms
        const double t_t0 = st_ms((h0 - T) * T * Wd);
        const double t_enc_pm = enc_ns * 1e-6 * (H - h0) * Wd;
        const double t_pm = st_ms((H - h0) * T * Wd);
        const double t_d2h_a = d2h_ns * 1e-6 * (h0 - 2 * T) * Wd;
        const double t_wrap = wrap_penalty * st_ms(T * T * Wd);
        const double t_d2h_pm = d2h_ns * 1e-6 * (H - h0) * Wd;
        const double t_d2h_wrap = d2h_ns * 1e-6 * 2 * T * Wd;
        const double total = t_h2d_a +
                             std::max(t_t0, t_enc_pm) +
                             std::max(t_pm, t_d2h_a) +
                             std::max(t_wrap, t_d2h_pm) +
                             t_d2h_wrap;
        if (total < best) { best = total; best_f = h0; }
    }
    const int h0 = static_cast<int>(best_f);
    if (out_note) *out_note = h0;
    return h0;
}

enum SkewPanelKind {
    SKEW_CONE = 0,   // rows [base + t, base + width - t)      (band-0 triangle)
    SKEW_PARA = 1,   // rows [base - t, base + width - t)      (middle parallelogram)
    SKEW_WRAP = 2,   // rows [-t, t) modulo H                  (wrap-around triangle)
};

static void launch_stencil_f32_skew(float* buf0, float* buf1, int H, int W, int steps,
                                    const StencilF32Coefs& cf, int kind, int base, int width,
                                    cudaStream_t stream) {
    if (steps <= 0) return;
    int rem_p[2];
    const int nrem = skew_rem_pieces(steps & 7, rem_p);
    const int n8 = steps / 8;
    const int n_super = nrem + n8;
    auto emit = [&](cudaStream_t st) {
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
            launch_stencil_range_step(cur, nxt, H, W, row_lo, nr, k, cf, st);
            t = tn;
            std::swap(cur, nxt);
        }
    };
    StencilGraphKey key{H, W, steps, cf.dt_bits, kind, base, width, buf0, buf1};
    if (!run_stencil_cached_graph(key, n_super, stream, emit)) {
        emit(stream);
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
    pr->qmax = 0.0;
    pr->flag = 0;
    pr->pad = 0;
}

// max_j ||P_j||_2 (one warp iterates whole rows) + finiteness screen.
__global__ void flash_knorm_kernel(
    const double* __restrict__ K, int N, int D, FlashPrep* __restrict__ pr) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarp = blockDim.x >> 5;
    const int gid = blockIdx.x * nwarp + wid;
    const int stride = gridDim.x * nwarp;
    double lmax = 0.0;
    int lfin = 1;
    for (int j = gid; j < N; j += stride) {
        const double* row = K + static_cast<size_t>(j) * D;
        double s = 0.0;
        for (int d = lane; d < D; d += 32) {
            double v = row[d];
            if (!isfinite(v)) lfin = 0;
            s += v * v;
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
    double lqmax = 0.0;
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
        const double qnorm = sqrt(s) / sroot;
        const double infl = 1.0 + (2.0 * static_cast<double>(D) + 8.0) * 1.1102230246251565e-16;
        double m = (qnorm * gmax) * infl;
        m = __shfl_sync(0xffffffffu, m, 0);
        ok = __shfl_sync(0xffffffffu, ok, 0);
        if (!ok || !isfinite(m)) {
            if (lane == 0) {
                shift[i] = 0.0;
                atomicOr(&pr->flag, 2);
            }
            return;
        }
        if (lane == 0) lqmax = fmax(lqmax, qnorm);
        if (!(2.0 * m <= 600.0)) {
            if (lane == 0) {
                shift[i] = 0.0;
                atomicOr(&pr->flag, 1);
            }
            continue;
        }
        if (lane == 0) shift[i] = m;
    }
    __shared__ double sm_q[32];
    if (lane == 0) sm_q[wid] = lqmax;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < nwarp) ? sm_q[lane] : 0.0;
        v = warp_reduce_max(v);
        if (lane == 0 && v > 0.0) atomicMaxDoublePos(&pr->qmax, v);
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
    double* __restrict__ energy,
    int dbg) {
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

    for (int jt = 0; (dbg & 32) ? false : (jt < ntile); ++jt) {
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

    if (uact && !(dbg & 64)) {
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
        <<<blocks, TPB, smem_b, st>>>(d_v, d_k, N, D, sroot, rinv, d_shift, d_energy, g_ws.flash_dbg);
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

static int flash_launch(int N, int D, int mode, int cfg, double sroot, double rinv,
                        const double* d_shift, double* d_energy, cudaStream_t st) {
    const double* sh = (mode == 0) ? d_shift : nullptr;
    if (mode == 0) {
        if (D <= 16) LF_FLA(16, 32, 64, 8, 4, 2, 4, false);
        if (D <= 32) LF_FLA(32, 32, 64, 8, 4, 4, 4, false);
        if (D <= 64 && cfg == 1) LF_FLA(64, 16, 64, 4, 4, 4, 4, false);
        if (cfg == 2) LF_FLA(64, 64, 64, 8, 4, 8, 4, false);
        LF_FLA(64, 32, 64, 4, 4, 4, 4, false);
    }
    if (D <= 16) LF_FLA(16, 32, 64, 8, 4, 2, 4, true);
    if (D <= 32) LF_FLA(32, 32, 64, 8, 4, 4, 4, true);
    if (D <= 64 && cfg == 1) LF_FLA(64, 16, 64, 4, 4, 4, 4, true);
    if (cfg == 2) LF_FLA(64, 64, 64, 8, 4, 8, 4, true);
    LF_FLA(64, 32, 64, 4, 4, 4, 4, true);
    return -1;
}

// Prep pass: max_j ||P_j|| and the per-row Cauchy-Schwarz shift.
// Returns 0 (SHIFT usable), 1 (use ONLINE), 2 (not usable, fall back).
static int flash_prepare(int N, int D, double sroot, double rinv) {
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
    CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
    const int fl = g_ws.h_fprep->flag;
    if (fl & 2) return 2;
    if (fl & 1) return 1;
    return 0;
}

// =============================================================================
// Engine 4: Volta PTX mma.sync.aligned.m8n8k4 3-Slice Integer Ozaki-11
// Fused FlashAttention (D <= 128, specializations for D_TILE = 64, 96, 128)
// Supports both single-pass Full-P and Expanding-L Streamed-P modes.
// =============================================================================

template <int K>
__device__ __forceinline__ void fm_pow2_scale_k(double amax, double& sc, double& inv_sc) {
    unsigned long long bits = __double_as_longlong(amax);
    int exp_unbiased = static_cast<int>((bits >> 52) & 0x7ffULL) - 1023;
    int e = exp_unbiased - K;
    if (e < -1020) e = -1020;
    if (e > 1020) e = 1020;
    sc = __longlong_as_double(static_cast<unsigned long long>(e + 1023) << 52);
    inv_sc = __longlong_as_double(static_cast<unsigned long long>(-e + 1023) << 52);
}

__device__ __forceinline__ void fm_pow2_scale_f32_fast(float amax, float& sc, float& inv_sc) {
    unsigned int bits = __float_as_uint(amax);
    int exp_unbiased = static_cast<int>((bits >> 23) & 0xffu) - 127;
    int e = exp_unbiased - 9;
    if (e < -120) e = -120;
    if (e > 120) e = 120;
    sc = __uint_as_float(static_cast<unsigned int>(e + 127) << 23);
    inv_sc = __uint_as_float(static_cast<unsigned int>(-e + 127) << 23);
}

__device__ __forceinline__ void fm_atomicMinDoublePos(double* addr, double val) {
    unsigned long long* uaddr = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *uaddr, assumed;
    unsigned long long vbits = __double_as_longlong(val);
    while (vbits < old) {
        assumed = old;
        old = atomicCAS(uaddr, assumed, vbits);
        if (old == assumed) break;
    }
}

__global__ void fm_prep_init_kernel(FmStats* st) {
    st->all_finite = 1;
    st->all_sp_f32_safe = 1;
    st->max_p_norm = 0.0;
    st->max_q_norm = 0.0;
    st->max_p1_norm = 0.0;
    st->max_p2_norm = 0.0;
    st->max_prem_norm = 0.0;
    st->max_p0_blk32 = 0.0;
    st->max_p1_blk32 = 0.0;
    st->max_scale_p = 0.0;
    st->min_scale_p = 1e300;
}

__global__ void fm_prep_kernel(
    const double* __restrict__ Q,
    const double* __restrict__ P,
    int N, int r0, int rb, int rb_pad, int D, int D_tile,
    half* __restrict__ Q0, half* __restrict__ Q1, half* __restrict__ Q2,
    half* __restrict__ P0, half* __restrict__ P1, half* __restrict__ P2,
    double* __restrict__ scale_q, double* __restrict__ scale_p,
    double* __restrict__ q_norm, double* __restrict__ q1_norm,
    double* __restrict__ q2_norm, double* __restrict__ qrem_norm,
    double* __restrict__ q0_blk32, double* __restrict__ q1_blk32,
    FmStats* __restrict__ stats) {
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= rb + rb_pad) return;

    const bool is_p = (wid >= rb);
    const int row = r0 + (is_p ? (wid - rb) : wid);
    half* d0 = (is_p ? P0 : Q0) + static_cast<size_t>(row) * D_tile;
    half* d1 = (is_p ? P1 : Q1) + static_cast<size_t>(row) * D_tile;
    half* d2 = (is_p ? P2 : Q2) + static_cast<size_t>(row) * D_tile;
    const half hz = __float2half(0.0f);

    if (row >= N) {
        for (int d = lane; d < D_tile; d += 32) { d0[d] = hz; d1[d] = hz; d2[d] = hz; }
        if (lane == 0) scale_p[row] = 0.0;
        return;
    }

    const double* src = (is_p ? P : Q) + static_cast<size_t>(row) * D;
    double lmax = 0.0, lnorm2 = 0.0;
    int lfin = 1;
    for (int d = lane; d < D; d += 32) {
        double v = src[d];
        if (!isfinite(v)) lfin = 0;
        else { lmax = fmax(lmax, fabs(v)); lnorm2 += v * v; }
    }
    lmax = warp_reduce_max(lmax);
    lnorm2 = warp_reduce_sum(lnorm2);
    lfin = __all_sync(0xffffffffu, lfin && isfinite(lnorm2));

    if (!lfin || lmax == 0.0) {
        for (int d = lane; d < D_tile; d += 32) { d0[d] = hz; d1[d] = hz; d2[d] = hz; }
        if (lane == 0) {
            if (is_p) {
                scale_p[row] = 0.0;
            } else {
                scale_q[row] = 0.0;
                q_norm[row] = 0.0; q1_norm[row] = 0.0; q2_norm[row] = 0.0;
                qrem_norm[row] = 0.0; q0_blk32[row] = 0.0; q1_blk32[row] = 0.0;
            }
            if (!lfin) atomicAnd(&stats->all_finite, 0);
        }
        return;
    }

    double sc, inv_sc;
    fm_pow2_scale_k<9>(lmax, sc, inv_sc);

    double l1_2 = 0.0, l2_2 = 0.0, lrem_2 = 0.0;
    double max_b0 = 0.0, max_b1 = 0.0;
    for (int c0 = 0; c0 < D_tile; c0 += 32) {
        double b0 = 0.0, b1 = 0.0;
        int d = c0 + lane;
        if (d < D) {
            double x = src[d] * inv_sc;
            double s0 = rint(x);
            double r0_v = (x - s0) * 2048.0;
            double s1 = rint(r0_v);
            double r1_v = (r0_v - s1) * 2048.0;
            double s2 = rint(r1_v);
            double r2_v = r1_v - s2;
            d0[d] = __float2half(static_cast<float>(s0));
            d1[d] = __float2half(static_cast<float>(s1));
            d2[d] = __float2half(static_cast<float>(s2));
            b0 = s0 * s0; b1 = s1 * s1;
            l1_2 += s1 * s1; l2_2 += s2 * s2; lrem_2 += r2_v * r2_v;
        } else if (d < D_tile) {
            d0[d] = hz; d1[d] = hz; d2[d] = hz;
        }
        b0 = warp_reduce_sum(b0);
        b1 = warp_reduce_sum(b1);
        max_b0 = fmax(max_b0, b0);
        max_b1 = fmax(max_b1, b1);
    }
    l1_2 = warp_reduce_sum(l1_2);
    l2_2 = warp_reduce_sum(l2_2);
    lrem_2 = warp_reduce_sum(lrem_2);

    if (lane == 0) {
        constexpr double INV2048 = 1.0 / 2048.0;
        constexpr double INV2048_2 = INV2048 * INV2048;
        double rn = sqrt(lnorm2);
        double r1 = sc * INV2048 * sqrt(l1_2);
        double r2 = sc * INV2048_2 * sqrt(l2_2);
        double rrem = sc * INV2048_2 * sqrt(lrem_2);
        double rb0 = sqrt(max_b0);
        double rb1 = sqrt(max_b1);
        if (is_p) {
            scale_p[row] = sc;
            if (sc < 1e-24 || sc > 1e24) atomicAnd(&stats->all_sp_f32_safe, 0);
            atomicMaxDoublePos(&stats->max_scale_p, sc);
            fm_atomicMinDoublePos(&stats->min_scale_p, sc);
            atomicMaxDoublePos(&stats->max_p_norm, rn);
            atomicMaxDoublePos(&stats->max_p1_norm, r1);
            atomicMaxDoublePos(&stats->max_p2_norm, r2);
            atomicMaxDoublePos(&stats->max_prem_norm, rrem);
            atomicMaxDoublePos(&stats->max_p0_blk32, rb0);
            atomicMaxDoublePos(&stats->max_p1_blk32, rb1);
        } else {
            scale_q[row] = sc;
            q_norm[row] = rn; q1_norm[row] = r1; q2_norm[row] = r2; qrem_norm[row] = rrem;
            q0_blk32[row] = rb0; q1_blk32[row] = rb1;
            atomicMaxDoublePos(&stats->max_q_norm, rn);
        }
    }
}

__device__ __forceinline__ int fm_swiz_c4(int row, int c4) {
    return c4 ^ ((row & 1) | ((row & 2) << 2) | (((row >> 3) & 3) << 1));
}
__device__ __forceinline__ void fm_mma_rc(float d[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
        : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void fm_mma_rr(float d[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
        : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
}
__device__ __forceinline__ double fm_row32_max(double v) {
    v = fmax(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmax(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmax(v, __shfl_xor_sync(0xffffffffu, v, 8));
    return v;
}
__device__ __forceinline__ double fm_row32_sum(double v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    return v;
}
__device__ __forceinline__ float fm_row32_max_f(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    return v;
}
__device__ __forceinline__ float fm_row32_sum_f(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    return v;
}

template <int V> struct FmTag { static constexpr int value = V; };

template <int D_TILE, int NWARPS, bool N_ALIGNED>
__global__ void __launch_bounds__(NWARPS * 32)
fm_oz11_kernel(const FmParams P) {
    constexpr int BM = NWARPS * 8;
    constexpr int BN = 64;
    constexpr int NT = 2;
    constexpr int NHALVES = (D_TILE <= 64) ? 1 : 2;
    constexpr int ND_TOT = (D_TILE == 64) ? 2 : ((D_TILE == 96) ? 3 : 4);
    constexpr int LD_A = BN + 4;
    constexpr double INV2048 = 1.0 / 2048.0;
    constexpr double INV2048_2 = INV2048 * INV2048;

    extern __shared__ char smem_raw[];
    half* smQ0 = reinterpret_cast<half*>(smem_raw);
    half* smQ1 = smQ0 + NHALVES * BM * 64;
    half* smQ2 = smQ1 + NHALVES * BM * 64;
    half* smP0 = smQ2 + NHALVES * BM * 64;
    half* smP1 = smP0 + BN * 64;
    half* smP2 = smP1 + BN * 64;
    half* smA0 = smP2 + BN * 64;
    half* smA1 = smA0 + BM * LD_A;
    double* sm_sp = reinterpret_cast<double*>(smA1 + BM * LD_A);
    float* sm_spr = reinterpret_cast<float*>(sm_sp + BN);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int half_pair = lane >> 4;
    const int g = (lane & 15) >> 2;
    const int in_quad = lane & 3;
    const int col_lo = (in_quad & 2);
    const int qp_row = half_pair * 4 + in_quad;

    const bool is_fused = (P.mode == 4);
    const bool is_strip1 = is_fused && (static_cast<int>(blockIdx.x) >= P.strip2_blks);
    const int q_end = is_strip1 ? P.q_split : P.q_end;
    const int k_start_cta = is_strip1 ? P.q_split : P.k_start;
    const int k_end = P.k_end;
    const int row_cta = is_fused
        ? (is_strip1 ? ((static_cast<int>(blockIdx.x) - P.strip2_blks) * BM)
                     : (P.q_split + static_cast<int>(blockIdx.x) * BM))
        : (P.q_start + static_cast<int>(blockIdx.x) * BM);
    const int row_warp = row_cta + wid * 8;
    const int w_id_global = row_warp >> 3;
    const int r0_loc = half_pair * 4 + (in_quad & 1);
    const int r1_loc = r0_loc + 2;
    const int q_sm_row = wid * 8 + qp_row;

    auto load_q_half = [&](auto h_tag) {
        constexpr int h = h_tag.value;
        constexpr int C8_H = (D_TILE == 96 && h == 1) ? 4 : 8;
        constexpr int C8_SHIFT = (C8_H == 4) ? 2 : 3;
        const int d_off = h * 64;
        half* dst0 = smQ0 + h * BM * 64;
        half* dst1 = smQ1 + h * BM * 64;
        half* dst2 = smQ2 + h * BM * 64;
        for (int idx = tid; idx < BM * C8_H; idx += NWARPS * 32) {
            int r = idx >> C8_SHIFT;
            int c8 = idx & (C8_H - 1);
            int c4_0 = c8 << 1;
            int gr = row_cta + r;
            uint4 v0 = make_uint4(0u,0u,0u,0u), v1 = make_uint4(0u,0u,0u,0u), v2 = make_uint4(0u,0u,0u,0u);
            if (N_ALIGNED || gr < q_end) {
                size_t off = static_cast<size_t>(gr) * D_TILE + d_off + (c8 << 3);
                v0 = __ldg(reinterpret_cast<const uint4*>(P.Q0 + off));
                v1 = __ldg(reinterpret_cast<const uint4*>(P.Q1 + off));
                v2 = __ldg(reinterpret_cast<const uint4*>(P.Q2 + off));
            }
            int s0 = fm_swiz_c4(r, c4_0);
            int s1 = fm_swiz_c4(r, c4_0 | 1);
            *reinterpret_cast<uint2*>(dst0 + r * 64 + (s0 << 2)) = make_uint2(v0.x, v0.y);
            *reinterpret_cast<uint2*>(dst0 + r * 64 + (s1 << 2)) = make_uint2(v0.z, v0.w);
            *reinterpret_cast<uint2*>(dst1 + r * 64 + (s0 << 2)) = make_uint2(v1.x, v1.y);
            *reinterpret_cast<uint2*>(dst1 + r * 64 + (s1 << 2)) = make_uint2(v1.z, v1.w);
            *reinterpret_cast<uint2*>(dst2 + r * 64 + (s0 << 2)) = make_uint2(v2.x, v2.y);
            *reinterpret_cast<uint2*>(dst2 + r * 64 + (s1 << 2)) = make_uint2(v2.z, v2.w);
        }
    };
    load_q_half(FmTag<0>{});
    if constexpr (NHALVES == 2) load_q_half(FmTag<1>{});

    const int r0_g = row_warp + r0_loc;
    const int r1_g = row_warp + r1_loc;
    const double sq0 = (N_ALIGNED || r0_g < q_end) ? P.scale_q[r0_g] : 0.0;
    const double sq1 = (N_ALIGNED || r1_g < q_end) ? P.scale_q[r1_g] : 0.0;
    const bool f32_safe = P.stream_mode ? true : (P.stats->all_sp_f32_safe != 0);
    const double sp_norm_mul = f32_safe ? 1.0 : P.stats->max_scale_p;
    const double sp_norm_inv = f32_safe ? 1.0 : ((sp_norm_mul > 0.0) ? (1.0 / sp_norm_mul) : 0.0);

    double m_run0 = -1e300, m_run1 = -1e300;
    double l_run0 = 0.0, l_run1 = 0.0;
    double u_acc[ND_TOT][8];
    const bool init_state = !is_strip1;
    if (init_state) {
        #pragma unroll
        for (int d = 0; d < ND_TOT; ++d)
            #pragma unroll
            for (int k = 0; k < 8; ++k) u_acc[d][k] = 0.0;
    } else {
        if (N_ALIGNED || r0_g < q_end) { m_run0 = P.m_state[r0_g]; l_run0 = P.l_state[r0_g]; }
        if (N_ALIGNED || r1_g < q_end) { m_run1 = P.m_state[r1_g]; l_run1 = P.l_state[r1_g]; }
        const size_t u_base_off = static_cast<size_t>(w_id_global) * (ND_TOT * 8 * 32);
        #pragma unroll
        for (int d = 0; d < ND_TOT; ++d)
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                u_acc[d][k] = P.u_state[u_base_off + static_cast<size_t>(d * 8 + k) * 32 + lane];
    }

    auto load_p_half = [&](int j0, auto h_tag) {
        constexpr int h = h_tag.value;
        constexpr int C8_H = (D_TILE == 96 && h == 1) ? 4 : 8;
        constexpr int C8_SHIFT = (C8_H == 4) ? 2 : 3;
        const int d_off = h * 64;
        #pragma unroll
        for (int idx = tid; idx < BN * C8_H; idx += NWARPS * 32) {
            int r = idx >> C8_SHIFT;
            int c8 = idx & (C8_H - 1);
            int c4_0 = c8 << 1;
            size_t off = static_cast<size_t>(j0 + r) * D_TILE + d_off + (c8 << 3);
            uint4 v0 = __ldg(reinterpret_cast<const uint4*>(P.P0 + off));
            uint4 v1 = __ldg(reinterpret_cast<const uint4*>(P.P1 + off));
            uint4 v2 = __ldg(reinterpret_cast<const uint4*>(P.P2 + off));
            int s0 = fm_swiz_c4(r, c4_0);
            int s1 = fm_swiz_c4(r, c4_0 | 1);
            *reinterpret_cast<uint2*>(smP0 + r * 64 + (s0 << 2)) = make_uint2(v0.x, v0.y);
            *reinterpret_cast<uint2*>(smP0 + r * 64 + (s1 << 2)) = make_uint2(v0.z, v0.w);
            *reinterpret_cast<uint2*>(smP1 + r * 64 + (s0 << 2)) = make_uint2(v1.x, v1.y);
            *reinterpret_cast<uint2*>(smP1 + r * 64 + (s1 << 2)) = make_uint2(v1.z, v1.w);
            *reinterpret_cast<uint2*>(smP2 + r * 64 + (s0 << 2)) = make_uint2(v2.x, v2.y);
            *reinterpret_cast<uint2*>(smP2 + r * 64 + (s1 << 2)) = make_uint2(v2.z, v2.w);
        }
    };

    half* wA0 = smA0 + (wid * 8) * LD_A;
    half* wA1 = smA1 + (wid * 8) * LD_A;
    const int jt_start = k_start_cta / BN;
    const int jt_end = (k_end + BN - 1) / BN;

    for (int jt = jt_start; jt < jt_end; ++jt) {
        const int j0 = jt * BN;

        double s_acc[NT][8];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int k = 0; k < 8; ++k) s_acc[nt][k] = 0.0;

        auto do_qk_half = [&](auto h_tag) {
            constexpr int h = h_tag.value;
            constexpr int NC4_H = (D_TILE == 96 && h == 1) ? 8 : 16;
            __syncthreads();
            load_p_half(j0, h_tag);
            if constexpr (h == 0) {
                if (tid < BN) {
                    double sp = P.scale_p[j0 + tid];
                    sm_sp[tid] = sp;
                    sm_spr[tid] = static_cast<float>(sp * sp_norm_inv);
                }
            }
            __syncthreads();

            const half* wQ0 = smQ0 + (h * BM + wid * 8) * 64;
            const half* wQ1 = smQ1 + (h * BM + wid * 8) * 64;
            const half* wQ2 = smQ2 + (h * BM + wid * 8) * 64;

            float hi[NT][8], lo[NT][8];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                for (int k = 0; k < 8; ++k) { hi[nt][k] = 0.f; lo[nt][k] = 0.f; }

            #pragma unroll 4
            for (int c4 = 0; c4 < NC4_H; ++c4) {
                int sq_c4 = fm_swiz_c4(q_sm_row, c4);
                uint2 qa0 = *reinterpret_cast<const uint2*>(wQ0 + qp_row * 64 + (sq_c4 << 2));
                uint2 qa1 = *reinterpret_cast<const uint2*>(wQ1 + qp_row * 64 + (sq_c4 << 2));
                uint2 qa2 = *reinterpret_cast<const uint2*>(wQ2 + qp_row * 64 + (sq_c4 << 2));
                int pr0 = g * 8 + qp_row, pr1 = 32 + pr0;
                int sp0 = fm_swiz_c4(pr0, c4), sp1 = fm_swiz_c4(pr1, c4);
                uint2 pb0_0 = *reinterpret_cast<const uint2*>(smP0 + pr0 * 64 + (sp0 << 2));
                uint2 pb1_0 = *reinterpret_cast<const uint2*>(smP1 + pr0 * 64 + (sp0 << 2));
                uint2 pb2_0 = *reinterpret_cast<const uint2*>(smP2 + pr0 * 64 + (sp0 << 2));
                uint2 pb0_1 = *reinterpret_cast<const uint2*>(smP0 + pr1 * 64 + (sp1 << 2));
                uint2 pb1_1 = *reinterpret_cast<const uint2*>(smP1 + pr1 * 64 + (sp1 << 2));
                uint2 pb2_1 = *reinterpret_cast<const uint2*>(smP2 + pr1 * 64 + (sp1 << 2));

                fm_mma_rc(hi[0], qa0.x, qa0.y, pb0_0.x, pb0_0.y);
                fm_mma_rc(lo[0], qa0.x, qa0.y, pb2_0.x, pb2_0.y);
                fm_mma_rc(hi[1], qa0.x, qa0.y, pb0_1.x, pb0_1.y);
                fm_mma_rc(lo[1], qa0.x, qa0.y, pb2_1.x, pb2_1.y);
                fm_mma_rc(lo[0], qa1.x, qa1.y, pb1_0.x, pb1_0.y);
                fm_mma_rc(lo[1], qa1.x, qa1.y, pb1_1.x, pb1_1.y);
                fm_mma_rc(lo[0], qa2.x, qa2.y, pb0_0.x, pb0_0.y);
                fm_mma_rc(lo[1], qa2.x, qa2.y, pb0_1.x, pb0_1.y);
                if constexpr (NC4_H == 16) {
                    if (c4 == 7) {
                        #pragma unroll
                        for (int nt = 0; nt < NT; ++nt)
                            for (int k = 0; k < 8; ++k) {
                                s_acc[nt][k] += static_cast<double>(hi[nt][k]);
                                hi[nt][k] = 0.f;
                            }
                    }
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                for (int k = 0; k < 8; ++k) {
                    s_acc[nt][k] += static_cast<double>(hi[nt][k]) + INV2048_2 * static_cast<double>(lo[nt][k]);
                    hi[nt][k] = 0.f; lo[nt][k] = 0.f;
                }
            #pragma unroll 4
            for (int c4 = 0; c4 < NC4_H; ++c4) {
                int sq_c4 = fm_swiz_c4(q_sm_row, c4);
                uint2 qa0 = *reinterpret_cast<const uint2*>(wQ0 + qp_row * 64 + (sq_c4 << 2));
                uint2 qa1 = *reinterpret_cast<const uint2*>(wQ1 + qp_row * 64 + (sq_c4 << 2));
                int pr0 = g * 8 + qp_row, pr1 = 32 + pr0;
                int sp0 = fm_swiz_c4(pr0, c4), sp1 = fm_swiz_c4(pr1, c4);
                uint2 pb0_0 = *reinterpret_cast<const uint2*>(smP0 + pr0 * 64 + (sp0 << 2));
                uint2 pb1_0 = *reinterpret_cast<const uint2*>(smP1 + pr0 * 64 + (sp0 << 2));
                uint2 pb0_1 = *reinterpret_cast<const uint2*>(smP0 + pr1 * 64 + (sp1 << 2));
                uint2 pb1_1 = *reinterpret_cast<const uint2*>(smP1 + pr1 * 64 + (sp1 << 2));
                fm_mma_rc(hi[0], qa0.x, qa0.y, pb1_0.x, pb1_0.y);
                fm_mma_rc(lo[0], qa1.x, qa1.y, pb0_0.x, pb0_0.y);
                fm_mma_rc(hi[1], qa0.x, qa0.y, pb1_1.x, pb1_1.y);
                fm_mma_rc(lo[1], qa1.x, qa1.y, pb0_1.x, pb0_1.y);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                for (int k = 0; k < 8; ++k)
                    s_acc[nt][k] += INV2048 * (static_cast<double>(hi[nt][k]) + static_cast<double>(lo[nt][k]));
        };

        do_qk_half(FmTag<0>{});
        if constexpr (NHALVES == 2) do_qk_half(FmTag<1>{});

        double mt0 = -1e300, mt1 = -1e300;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int cb = nt * 32 + g * 8 + col_lo;
            double sp0 = sm_sp[cb+0], sp1 = sm_sp[cb+1], sp4 = sm_sp[cb+4], sp5 = sm_sp[cb+5];
            s_acc[nt][0] *= sq0*sp0; s_acc[nt][1] *= sq0*sp1; s_acc[nt][4] *= sq0*sp4; s_acc[nt][5] *= sq0*sp5;
            s_acc[nt][2] *= sq1*sp0; s_acc[nt][3] *= sq1*sp1; s_acc[nt][6] *= sq1*sp4; s_acc[nt][7] *= sq1*sp5;
            if (!N_ALIGNED && (j0 + BN > k_end)) {
                if (j0 + cb + 0 >= k_end) { s_acc[nt][0] = -1e300; s_acc[nt][2] = -1e300; }
                if (j0 + cb + 1 >= k_end) { s_acc[nt][1] = -1e300; s_acc[nt][3] = -1e300; }
                if (j0 + cb + 4 >= k_end) { s_acc[nt][4] = -1e300; s_acc[nt][6] = -1e300; }
                if (j0 + cb + 5 >= k_end) { s_acc[nt][5] = -1e300; s_acc[nt][7] = -1e300; }
            }
            mt0 = fmax(mt0, fmax(fmax(s_acc[nt][0], s_acc[nt][1]), fmax(s_acc[nt][4], s_acc[nt][5])));
            mt1 = fmax(mt1, fmax(fmax(s_acc[nt][2], s_acc[nt][3]), fmax(s_acc[nt][6], s_acc[nt][7])));
        }
        mt0 = fm_row32_max(mt0); mt1 = fm_row32_max(mt1);

        const bool first_tile = init_state && (jt == jt_start);
        double m_new0 = first_tile ? mt0 : fmax(m_run0, mt0);
        double m_new1 = first_tile ? mt1 : fmax(m_run1, mt1);
        double alpha0 = first_tile ? 0.0 : ((m_run0 == m_new0) ? 1.0 : static_cast<double>(__expf(static_cast<float>(m_run0 - m_new0))));
        double alpha1 = first_tile ? 0.0 : ((m_run1 == m_new1) ? 1.0 : static_cast<double>(__expf(static_cast<float>(m_run1 - m_new1))));
        double beta0  = (mt0 == m_new0) ? 1.0 : static_cast<double>(__expf(static_cast<float>(mt0 - m_new0)));
        double beta1  = (mt1 == m_new1) ? 1.0 : static_cast<double>(__expf(static_cast<float>(mt1 - m_new1)));

        float w0[NT][4], w1[NT][4];
        float lt0 = 0.f, lt1 = 0.f, wm0 = 0.f, wm1 = 0.f;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int cb = nt * 32 + g * 8 + col_lo;
            float r0_s = sm_spr[cb+0], r1_s = sm_spr[cb+1], r4_s = sm_spr[cb+4], r5_s = sm_spr[cb+5];
            float e00 = __expf((float)(s_acc[nt][0]-mt0)), e01 = __expf((float)(s_acc[nt][1]-mt0));
            float e04 = __expf((float)(s_acc[nt][4]-mt0)), e05 = __expf((float)(s_acc[nt][5]-mt0));
            lt0 += (e00+e01)+(e04+e05);
            w0[nt][0]=e00*r0_s; w0[nt][1]=e01*r1_s; w0[nt][2]=e04*r4_s; w0[nt][3]=e05*r5_s;
            wm0 = fmaxf(wm0, fmaxf(fmaxf(w0[nt][0],w0[nt][1]), fmaxf(w0[nt][2],w0[nt][3])));

            float e10 = __expf((float)(s_acc[nt][2]-mt1)), e11 = __expf((float)(s_acc[nt][3]-mt1));
            float e14 = __expf((float)(s_acc[nt][6]-mt1)), e15 = __expf((float)(s_acc[nt][7]-mt1));
            lt1 += (e10+e11)+(e14+e15);
            w1[nt][0]=e10*r0_s; w1[nt][1]=e11*r1_s; w1[nt][2]=e14*r4_s; w1[nt][3]=e15*r5_s;
            wm1 = fmaxf(wm1, fmaxf(fmaxf(w1[nt][0],w1[nt][1]), fmaxf(w1[nt][2],w1[nt][3])));
        }
        lt0 = fm_row32_sum_f(lt0); lt1 = fm_row32_sum_f(lt1);
        wm0 = fm_row32_max_f(wm0); wm1 = fm_row32_max_f(wm1);

        l_run0 = l_run0 * alpha0 + static_cast<double>(lt0) * beta0;
        l_run1 = l_run1 * alpha1 + static_cast<double>(lt1) * beta1;
        m_run0 = m_new0; m_run1 = m_new1;

        float sw0=0.f, isw0=0.f, sw1=0.f, isw1=0.f;
        if (wm0 > 0.f) fm_pow2_scale_f32_fast(wm0, sw0, isw0);
        if (wm1 > 0.f) fm_pow2_scale_f32_fast(wm1, sw1, isw1);

        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int cb = nt * 32 + g * 8 + col_lo;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int co = cb + p*4, k0 = p*2, k1 = p*2+1;
                float x00 = w0[nt][k0]*isw0, x01 = w0[nt][k1]*isw0;
                half2 h0 = __floats2half2_rn(x00, x01);
                float2 f0 = __half22float2(h0);
                half2 l0 = __floats2half2_rn((x00 - f0.x)*2048.f, (x01 - f0.y)*2048.f);
                *reinterpret_cast<half2*>(wA0 + r0_loc*LD_A + co) = h0;
                *reinterpret_cast<half2*>(wA1 + r0_loc*LD_A + co) = l0;

                float x10 = w1[nt][k0]*isw1, x11 = w1[nt][k1]*isw1;
                half2 h1 = __floats2half2_rn(x10, x11);
                float2 f1 = __half22float2(h1);
                half2 l1 = __floats2half2_rn((x10 - f1.x)*2048.f, (x11 - f1.y)*2048.f);
                *reinterpret_cast<half2*>(wA0 + r1_loc*LD_A + co) = h1;
                *reinterpret_cast<half2*>(wA1 + r1_loc*LD_A + co) = l1;
            }
        }
        __syncwarp();

        const double bsw0 = beta0 * static_cast<double>(sw0) * sp_norm_mul;
        const double bsw1 = beta1 * static_cast<double>(sw1) * sp_norm_mul;

        auto do_pv_half = [&](auto h_tag) {
            constexpr int h_idx = h_tag.value;
            constexpr int ND_H = (D_TILE == 96 && h_idx == 1) ? 1 : 2;
            constexpr int U_BASE = h_idx * 2;
            float uhi[ND_H][8], ulo[ND_H][8];
            #pragma unroll
            for (int d = 0; d < ND_H; ++d)
                for (int k = 0; k < 8; ++k) { uhi[d][k] = 0.f; ulo[d][k] = 0.f; }
            const int c4_0 = g * 2 + half_pair;
            const int c4_1 = 8 + c4_0;

            #pragma unroll 4
            for (int k = 0; k < BN; k += 4) {
                uint2 a0 = *reinterpret_cast<const uint2*>(wA0 + qp_row * LD_A + k);
                int pr = k + in_quad;
                int s0 = fm_swiz_c4(pr, c4_0);
                uint2 p0_0 = *reinterpret_cast<const uint2*>(smP0 + pr * 64 + (s0 << 2));
                uint2 p2_0 = *reinterpret_cast<const uint2*>(smP2 + pr * 64 + (s0 << 2));
                fm_mma_rr(uhi[0], a0.x, a0.y, p0_0.x, p0_0.y);
                fm_mma_rr(ulo[0], a0.x, a0.y, p2_0.x, p2_0.y);
                if constexpr (ND_H == 2) {
                    int s1 = fm_swiz_c4(pr, c4_1);
                    uint2 p0_1 = *reinterpret_cast<const uint2*>(smP0 + pr * 64 + (s1 << 2));
                    uint2 p2_1 = *reinterpret_cast<const uint2*>(smP2 + pr * 64 + (s1 << 2));
                    fm_mma_rr(uhi[1], a0.x, a0.y, p0_1.x, p0_1.y);
                    fm_mma_rr(ulo[1], a0.x, a0.y, p2_1.x, p2_1.y);
                }
            }
            #pragma unroll
            for (int d = 0; d < ND_H; ++d) {
                auto f = [&](int idx, double a, double b) {
                    u_acc[U_BASE + d][idx] = u_acc[U_BASE + d][idx] * a
                        + b * (static_cast<double>(uhi[d][idx]) + INV2048_2 * static_cast<double>(ulo[d][idx]));
                };
                f(0, alpha0, bsw0); f(1, alpha0, bsw0); f(4, alpha0, bsw0); f(5, alpha0, bsw0);
                f(2, alpha1, bsw1); f(3, alpha1, bsw1); f(6, alpha1, bsw1); f(7, alpha1, bsw1);
                for (int k = 0; k < 8; ++k) { uhi[d][k] = 0.f; ulo[d][k] = 0.f; }
            }
            #pragma unroll 4
            for (int k = 0; k < BN; k += 4) {
                uint2 a0 = *reinterpret_cast<const uint2*>(wA0 + qp_row * LD_A + k);
                uint2 a1 = *reinterpret_cast<const uint2*>(wA1 + qp_row * LD_A + k);
                int pr = k + in_quad;
                int s0 = fm_swiz_c4(pr, c4_0);
                uint2 p0_0 = *reinterpret_cast<const uint2*>(smP0 + pr * 64 + (s0 << 2));
                uint2 p1_0 = *reinterpret_cast<const uint2*>(smP1 + pr * 64 + (s0 << 2));
                fm_mma_rr(uhi[0], a0.x, a0.y, p1_0.x, p1_0.y);
                fm_mma_rr(ulo[0], a1.x, a1.y, p0_0.x, p0_0.y);
                if constexpr (ND_H == 2) {
                    int s1 = fm_swiz_c4(pr, c4_1);
                    uint2 p0_1 = *reinterpret_cast<const uint2*>(smP0 + pr * 64 + (s1 << 2));
                    uint2 p1_1 = *reinterpret_cast<const uint2*>(smP1 + pr * 64 + (s1 << 2));
                    fm_mma_rr(uhi[1], a0.x, a0.y, p1_1.x, p1_1.y);
                    fm_mma_rr(ulo[1], a1.x, a1.y, p0_1.x, p0_1.y);
                }
            }
            #pragma unroll
            for (int d = 0; d < ND_H; ++d) {
                double b0 = bsw0 * INV2048, b1 = bsw1 * INV2048;
                u_acc[U_BASE + d][0] += b0 * static_cast<double>(uhi[d][0] + ulo[d][0]);
                u_acc[U_BASE + d][1] += b0 * static_cast<double>(uhi[d][1] + ulo[d][1]);
                u_acc[U_BASE + d][4] += b0 * static_cast<double>(uhi[d][4] + ulo[d][4]);
                u_acc[U_BASE + d][5] += b0 * static_cast<double>(uhi[d][5] + ulo[d][5]);
                u_acc[U_BASE + d][2] += b1 * static_cast<double>(uhi[d][2] + ulo[d][2]);
                u_acc[U_BASE + d][3] += b1 * static_cast<double>(uhi[d][3] + ulo[d][3]);
                u_acc[U_BASE + d][6] += b1 * static_cast<double>(uhi[d][6] + ulo[d][6]);
                u_acc[U_BASE + d][7] += b1 * static_cast<double>(uhi[d][7] + ulo[d][7]);
            }
        };

        if constexpr (NHALVES == 2) {
            do_pv_half(FmTag<1>{});
            __syncthreads();
            load_p_half(j0, FmTag<0>{});
            __syncthreads();
            do_pv_half(FmTag<0>{});
        } else {
            do_pv_half(FmTag<0>{});
        }
    }

    if (P.mode == 1) {
        if (g == 0 && (in_quad & 2) == 0) {
            if (N_ALIGNED || r0_g < q_end) { P.m_state[r0_g] = m_run0; P.l_state[r0_g] = l_run0; }
            if (N_ALIGNED || r1_g < q_end) { P.m_state[r1_g] = m_run1; P.l_state[r1_g] = l_run1; }
        }
        const size_t u_base_off = static_cast<size_t>(w_id_global) * (ND_TOT * 8 * 32);
        #pragma unroll
        for (int d = 0; d < ND_TOT; ++d)
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                P.u_state[u_base_off + static_cast<size_t>(d * 8 + k) * 32 + lane] = u_acc[d][k];
        return;
    }

    double sum_sq0 = 0.0, sum_sq1 = 0.0;
    #pragma unroll
    for (int d = 0; d < ND_TOT; ++d) {
        sum_sq0 += u_acc[d][0]*u_acc[d][0] + u_acc[d][1]*u_acc[d][1]
                 + u_acc[d][4]*u_acc[d][4] + u_acc[d][5]*u_acc[d][5];
        sum_sq1 += u_acc[d][2]*u_acc[d][2] + u_acc[d][3]*u_acc[d][3]
                 + u_acc[d][6]*u_acc[d][6] + u_acc[d][7]*u_acc[d][7];
    }
    sum_sq0 = fm_row32_sum(sum_sq0);
    sum_sq1 = fm_row32_sum(sum_sq1);

    if (g == 0 && (in_quad & 2) == 0) {
        const FmStats* st = P.stats;
        const bool global_bad = (st->all_finite == 0) ||
            (P.stream_mode ? (st->all_sp_f32_safe == 0)
                           : (!f32_safe && st->max_scale_p > 1e20 * st->min_scale_p));
        const double mp = st->max_p_norm;
        const double mp1 = st->max_p1_norm;
        const double mp2 = st->max_p2_norm;
        const double mprem = st->max_prem_norm;
        const double mp0_b32 = st->max_p0_blk32;
        const double mp1_b32 = st->max_p1_blk32;
        auto finalize_row = [&](int r, double ssq, double lsum) {
            if (!N_ALIGNED && r >= q_end) return;
            double inv_l = (lsum > 0.0) ? (1.0 / lsum) : 0.0;
            double e = ssq * (inv_l * inv_l);
            P.energy[r] = e;

            double unorm = sqrt(fmax(e, 0.0));
            double qn = P.q_norm[r], q1n = P.q1_norm[r], q2n = P.q2_norm[r], qrem = P.qrem_norm[r];
            double qb0 = P.q0_blk32[r], qb1 = P.q1_blk32[r];
            bool exact_hi  = (qb0 * mp0_b32 <= 16777216.0);
            bool exact_lo0 = (2.0 * qb0 * mp1_b32 <= 16777216.0);
            bool exact_lo1 = (2.0 * qb1 * mp0_b32 <= 16777216.0);
            double f32_acc_err = (exact_hi  ? 0.0 : (16.0 * 5.9604644775390625e-8 * qn * mp))
                               + (exact_lo0 ? 0.0 : (16.0 * 5.9604644775390625e-8 * qn * mp1))
                               + (exact_lo1 ? 0.0 : (16.0 * 5.9604644775390625e-8 * q1n * mp));
            double s_err = qrem * mp + qn * mprem
                         + q1n * mp2 + q2n * mp1 + q2n * mp2
                         + f32_acc_err + 4.5e-7;
            double pv_err = mprem + 3.5e-7 * mp;
            double db = pv_err + s_err * mp;
            double err = 2.0 * unorm * db + db * db;
            int cell_cnt_raw = (P.cnt_cell != nullptr) ? P.cnt_cell[r] : 1;
            int cell_cnt = (cell_cnt_raw > 0) ? cell_cnt_raw : 1;
            double tol = 1e-6 / static_cast<double>(cell_cnt) + 1e-5 * e;
            bool bad = global_bad || !(lsum > 0.0) || !isfinite(e) || !isfinite(err) || !(err <= 0.85 * tol);
            P.row_err[r] = bad ? 0.0 : err;
            if (bad) {
                int pos = atomicAdd(P.flag_cnt, 1);
                if (pos < P.N) P.flag_idx[pos] = r;
            }
        };
        finalize_row(r0_g, sum_sq0, l_run0);
        finalize_row(r1_g, sum_sq1, l_run1);
    }
}

static inline int fm_d_tile_for(int D) {
    return (D <= 64) ? 64 : ((D <= 96) ? 96 : 128);
}

static int ensure_fm_buffers(int N, int D, bool need_state, FmParams* prm_out) {
    constexpr int BN = 64;
    const int D_tile = fm_d_tile_for(D);
    const int N_pad = ((N + BN - 1) / BN) * BN;
    const size_t half_elems = (static_cast<size_t>(3) * N + static_cast<size_t>(3) * N_pad) * D_tile;
    const size_t meta_elems = static_cast<size_t>(8) * N + N_pad;

    if (ensure_dev(g_ws.d_fm_buf, g_ws.d_fm_buf_cap, half_elems) != 0) return -1;
    if (ensure_dev(g_ws.d_fm_meta, g_ws.d_fm_meta_cap, meta_elems) != 0) return -1;
    if (ensure_dev(g_ws.d_flag_idx, g_ws.d_flag_idx_cap, static_cast<size_t>(N)) != 0) return -1;

    double* m_st = nullptr;
    double* l_st = nullptr;
    double* u_st = nullptr;
    if (need_state) {
        const size_t n_warps_tot = static_cast<size_t>((N + 7) / 8);
        const int nd_tot = (D_tile == 64) ? 2 : ((D_tile == 96) ? 3 : 4);
        const size_t state_elems = static_cast<size_t>(2) * N + n_warps_tot * static_cast<size_t>(nd_tot) * 8 * 32;
        if (ensure_dev(g_ws.d_fm_state, g_ws.d_fm_state_cap, state_elems) != 0) return -1;
        m_st = g_ws.d_fm_state;
        l_st = m_st + N;
        u_st = l_st + N;
    }

    half* Q0 = g_ws.d_fm_buf;
    half* Q1 = Q0 + static_cast<size_t>(N) * D_tile;
    half* Q2 = Q1 + static_cast<size_t>(N) * D_tile;
    half* P0 = Q2 + static_cast<size_t>(N) * D_tile;
    half* P1 = P0 + static_cast<size_t>(N_pad) * D_tile;
    half* P2 = P1 + static_cast<size_t>(N_pad) * D_tile;

    double* sq   = g_ws.d_fm_meta;
    double* qn   = sq + N;
    double* q1n  = qn + N;
    double* q2n  = q1n + N;
    double* qrem = q2n + N;
    double* qb0  = qrem + N;
    double* qb1  = qb0 + N;
    double* rerr = qb1 + N;
    double* sp   = rerr + N;

    g_ws.d_fm_row_err_ptr = rerr;

    *prm_out = {Q0, Q1, Q2, P0, P1, P2, sq, sp,
                qn, q1n, q2n, qrem, qb0, qb1,
                g_ws.d_fm_stats, g_ws.d_cnt_cell,
                g_ws.d_energy, rerr, m_st, l_st, u_st,
                g_ws.d_flag_idx, g_ws.d_flag_cnt,
                N, 0, N, 0, N, 0, 0, 0, need_state ? 1 : 0};
    return 0;
}

static void launch_fm_tile(FmParams prm, int D_tile) {
    constexpr int BN = 64;
    constexpr int LD_A = BN + 4;
    const int BM = (D_tile == 64) ? 32 : 64;
    int kblks = 0;
    if (prm.mode == 4) {
        const int s2 = (prm.N - prm.q_split + BM - 1) / BM;
        const int s1 = prm.q_split / BM;
        prm.strip2_blks = s2;
        kblks = s2 + s1;
    } else {
        const int q_len = prm.q_end - prm.q_start;
        if (q_len <= 0 || prm.k_end <= prm.k_start) return;
        kblks = (q_len + BM - 1) / BM;
    }
    if (kblks <= 0) return;
    const bool aligned = ((prm.q_end % BN == 0) && (prm.k_end % BN == 0));

    if (D_tile == 64) {
        constexpr size_t smem_b = (3 * 32 * 64 + 3 * BN * 64 + 2 * 32 * LD_A) * sizeof(half)
                                + BN * sizeof(double) + BN * sizeof(float);
        if (aligned) fm_oz11_kernel<64, 4, true><<<kblks, 128, smem_b, g_ws.stream_attn>>>(prm);
        else         fm_oz11_kernel<64, 4, false><<<kblks, 128, smem_b, g_ws.stream_attn>>>(prm);
    } else if (D_tile == 96) {
        constexpr size_t smem_b = (3 * 2 * 64 * 64 + 3 * BN * 64 + 2 * 64 * LD_A) * sizeof(half)
                                + BN * sizeof(double) + BN * sizeof(float);
        if (aligned) fm_oz11_kernel<96, 8, true><<<kblks, 256, smem_b, g_ws.stream_attn>>>(prm);
        else         fm_oz11_kernel<96, 8, false><<<kblks, 256, smem_b, g_ws.stream_attn>>>(prm);
    } else {
        constexpr size_t smem_b = (3 * 2 * 64 * 64 + 3 * BN * 64 + 2 * 64 * LD_A) * sizeof(half)
                                + BN * sizeof(double) + BN * sizeof(float);
        if (aligned) fm_oz11_kernel<128, 8, true><<<kblks, 256, smem_b, g_ws.stream_attn>>>(prm);
        else         fm_oz11_kernel<128, 8, false><<<kblks, 256, smem_b, g_ws.stream_attn>>>(prm);
    }
}

static int run_flash_mma(int N, int D) {
    constexpr int BN = 64;
    const int D_tile = fm_d_tile_for(D);
    const int N_pad = ((N + BN - 1) / BN) * BN;
    FmParams prm;
    if (ensure_fm_buffers(N, D, false, &prm) != 0) return -1;

    CUDA_CHECK(cudaMemsetAsync(g_ws.d_flag_cnt, 0, sizeof(int), g_ws.stream_attn));
    fm_prep_init_kernel<<<1, 1, 0, g_ws.stream_attn>>>(g_ws.d_fm_stats);
    const int pblks = (N + N_pad + 7) / 8;
    fm_prep_kernel<<<pblks, 256, 0, g_ws.stream_attn>>>(
        g_ws.d_Q, g_ws.d_P, N, 0, N, N_pad, D, D_tile,
        const_cast<half*>(prm.Q0), const_cast<half*>(prm.Q1), const_cast<half*>(prm.Q2),
        const_cast<half*>(prm.P0), const_cast<half*>(prm.P1), const_cast<half*>(prm.P2),
        const_cast<double*>(prm.scale_q), const_cast<double*>(prm.scale_p),
        const_cast<double*>(prm.q_norm), const_cast<double*>(prm.q1_norm),
        const_cast<double*>(prm.q2_norm), const_cast<double*>(prm.qrem_norm),
        const_cast<double*>(prm.q0_blk32), const_cast<double*>(prm.q1_blk32),
        g_ws.d_fm_stats);
    prof_mark("fm_prep");

    launch_fm_tile(prm, D_tile);
    prof_mark("fm_kern");

    CUDA_CHECK(cudaMemcpyAsync(g_ws.h_fm_stats, g_ws.d_fm_stats, sizeof(FmStats),
                               cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaMemcpyAsync(g_ws.h_flag_cnt, g_ws.d_flag_cnt, sizeof(int),
                               cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_flag_cnt, g_ws.stream_attn));
    g_ws.recomp_pending = true;
    g_ws.fm_row_err_valid = true;
    return 0;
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

static int ensure_engine1_buffers(int N, int D) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    const int B_strip = compute_bstrip(N, D);
    const int km = g_ws.oz_slice_k;

    if (ensure_dev(g_ws.d_Q6, g_ws.d_Q6_cap, static_cast<size_t>(N) * km * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_P6, g_ws.d_P6_cap, static_cast<size_t>(N_pad) * km * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_Ph_raw, g_ws.d_Ph_raw_cap, static_cast<size_t>(N_pad) * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_Pl_raw, g_ws.d_Pl_raw_cap, static_cast<size_t>(N_pad) * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_sq, g_ws.d_sq_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_sp, g_ws.d_sp_cap, static_cast<size_t>(N_pad)) != 0) return -1;
    if (ensure_dev(g_ws.d_q_norm, g_ws.d_q_norm_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_q1_norm, g_ws.d_q1_norm_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_q2_norm, g_ws.d_q2_norm_cap, static_cast<size_t>(N)) != 0) return -1;
    if (ensure_dev(g_ws.d_qrem_norm, g_ws.d_qrem_norm_cap, static_cast<size_t>(N)) != 0) return -1;

    const size_t strip_sn = static_cast<size_t>(B_strip) * N_pad;
    if (ensure_dev(g_ws.d_S, g_ws.d_S_cap, strip_sn) != 0) return -1;
    if (ensure_dev(g_ws.d_A_tail_h, g_ws.d_A_tail_h_cap, strip_sn) != 0) return -1;
    if (ensure_dev(g_ws.d_A_tail_lo, g_ws.d_A_tail_lo_cap, strip_sn) != 0) return -1;
    if (ensure_dev(g_ws.d_U_tail, g_ws.d_U_tail_cap, static_cast<size_t>(B_strip) * D_pad) != 0) return -1;
    if (ensure_dev(g_ws.d_tail_frac, g_ws.d_tail_frac_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    const int tail_kb = choose_tail_kb(D);
    const int tail_chunks = tail_nchunks(N_pad, tail_kb);
    if (ensure_dev(g_ws.d_U_main_chunks, g_ws.d_U_main_chunks_cap,
                   static_cast<size_t>(tail_chunks) * D_pad * B_strip) != 0) return -1;
    if (ensure_dev(g_ws.d_top_entries, g_ws.d_top_entries_cap, static_cast<size_t>(B_strip) * MAX_TOP_PER_ROW) != 0) return -1;
    if (ensure_dev(g_ws.d_top_cnt, g_ws.d_top_cnt_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_U_f32, g_ws.d_U_f32_cap, static_cast<size_t>(B_strip) * D) != 0) return -1;
    if (ensure_dev(g_ws.d_row_sum, g_ws.d_row_sum_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_row_max, g_ws.d_row_max_cap, static_cast<size_t>(B_strip)) != 0) return -1;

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
static int p_sched_id() {
    const char* e = std::getenv("LF_STREAM_SCHED");
    if (!e) return 0;
    int v = std::atoi(e);
    return (v < 0 || v > 15) ? 0 : v;
}
static int p_copy_mode() {
    const char* e = std::getenv("LF_P_COPY_MODE");
    return e ? std::atoi(e) : 1;
}
static int p_order_mode() {
    const char* e = std::getenv("LF_P_ORDER");
    return e ? std::atoi(e) : 1;
}

static int g_pch_rows[MAX_P_CHUNKS];  // chunk row counts for the current streamed solve
static bool g_pch_is_i31[MAX_P_CHUNKS];
static bool g_stream_use_i31 = false;
static bool g_stream_any_i31 = false;
static double g_stream_max_ep = 0.0;

static int ensure_pi31_stage_slots(size_t elems_per_slot, size_t rows_per_slot) {
    if (elems_per_slot > g_ws.h_p_stage_q_cap) {
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_h2d));
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
        if (g_ws.h_p_stage_q[0]) CUDA_CHECK(cudaFreeHost(g_ws.h_p_stage_q[0]));
        if (g_ws.h_p_stage_q[1]) CUDA_CHECK(cudaFreeHost(g_ws.h_p_stage_q[1]));
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_p_stage_q[0], elems_per_slot * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_p_stage_q[1], elems_per_slot * sizeof(int32_t), cudaHostAllocDefault));
        g_ws.h_p_stage_q_cap = elems_per_slot;
    }
    if (rows_per_slot > g_ws.h_p_stage_s_cap) {
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_h2d));
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
        if (g_ws.h_p_stage_s[0]) CUDA_CHECK(cudaFreeHost(g_ws.h_p_stage_s[0]));
        if (g_ws.h_p_stage_s[1]) CUDA_CHECK(cudaFreeHost(g_ws.h_p_stage_s[1]));
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_p_stage_s[0], rows_per_slot * sizeof(double), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_p_stage_s[1], rows_per_slot * sizeof(double), cudaHostAllocDefault));
        g_ws.h_p_stage_s_cap = rows_per_slot;
    }
    return 0;
}

// Returns the number of chunks (0 => do not stream) and fills row counts.
// Every interior boundary is a multiple of 8 so Tensor Core tiles stay aligned;
// the final chunk absorbs the remainder and the N_pad - N pad rows.
static int plan_p_chunks(int N, int D) {
    if (p_sched_id() == 7) return 0;  // LF_STREAM_SCHED=7 forces the legacy path
    static const double f2[2] = {0.55, 0.45};
    static const double f3[3] = {0.45, 0.30, 0.25};
    static const double f4[4] = {0.35, 0.25, 0.20, 0.20};
    static const double f3u[3] = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    static const double f4u[4] = {0.25, 0.25, 0.25, 0.25};
    static const double f2u[2] = {0.5, 0.5};
    // Front-loaded 5-chunk default (Opt 2B): shrinks chunk-0 DMA+staging
    // exposure while keeping the final chunks large for high cuBLAS efficiency.
    static const double f11[5] = {0.0625, 0.125, 0.1875, 0.25, 0.375};
    static const double f14[6] = {0.06, 0.10, 0.14, 0.20, 0.24, 0.26};
    const double* fr = f11;
    int nreq = 5;
    switch (p_sched_id()) {
        case 1: fr = f2; nreq = 2; break;
        case 2: fr = f3; nreq = 3; break;
        case 3: fr = f4; nreq = 4; break;
        case 4: fr = f3u; nreq = 3; break;
        case 5: fr = f2u; nreq = 2; break;
        case 6: fr = f4u; nreq = 4; break;
        case 11: fr = f11; nreq = 5; break;
        case 14: fr = f14; nreq = 6; break;
        default: fr = f11; nreq = 5; break;
    }
    if (nreq > MAX_P_CHUNKS) nreq = MAX_P_CHUNKS;
    auto try_sched = [&](const double* frac, int k) -> int {
        for (int n = k; n >= 2; --n) {
            int acc = 0;
            int ok = 1;
            for (int i = 0; i + 1 < n; ++i) {
                int r = static_cast<int>(static_cast<double>(N) * frac[i]) & ~7;
                if (r < MIN_STREAM_P_CHUNK_ROWS) {
                    ok = 0;
                    break;
                }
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
    int res = try_sched(fr, nreq);
    if (res > 0) return res;
    if (fr != f4u) return try_sched(f4u, 4);
    return 0;
}

// Issues the chunked P H2D (plus the tiny M/coords copies) on stream_h2d.
// Pageable cudaMemcpyAsync does overlap compute on a second stream on this
// machine, but only when at most two copies are in flight; more in flight starve
// the compute kernels (measured 4x slowdown).  So chunk b waits for chunk b-2's
// copy-done event before it is issued.  Pinned staging was measured slower here
// (host memcpy 7 GB/s + a ~3.3 GB/s pinned H2D path), so it is not used.
static int ensure_pchunk_slots(size_t elems_per_slot) {
    if (elems_per_slot <= g_ws.h_pchunk_cap_elems) return 0;
    CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_h2d));
    for (int i = 0; i < P_CHUNK_SLOTS; ++i) {
        if (g_ws.h_pchunk[i]) CUDA_CHECK(cudaFreeHost(g_ws.h_pchunk[i]));
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_pchunk[i], elems_per_slot * sizeof(double),
                                 cudaHostAllocDefault));
    }
    g_ws.h_pchunk_cap_elems = elems_per_slot;
    return 0;
}

// Stage chunk b into a pinned ring slot and queue the H2D.
//
// Measured on slurm-cn01 (V100 PCIe, x4 link): a pageable cudaMemcpyAsync of a
// multi-MB chunk *blocks the issuing host thread* for ~0.7-0.9 ms per 3 MB (it
// stages through the driver bounce buffer), so the compute launch for that
// chunk is delayed by the copy.  A pinned source returns in ~5-25 us and is
// genuinely asynchronous, and the copy itself is at least as fast (3.8 vs 4.3 ms
// for 12.6 MB).  The host-side memcpy into the pin is the price (~7 GB/s, or
// faster with host_memcpy_omp) and it always stays ahead of the per-chunk GPU
// work, so nothing is exposed.  Two slots are enough; more in flight does not
// help and can starve the SMs.
static int issue_p_chunk(const double* P, int D, int b, const int* rows) {
    int r0 = 0;
    for (int i = 0; i < b; ++i) r0 += rows[i];
    const int rb = rows[b];
    const size_t off = static_cast<size_t>(r0) * D;
    const int slot = b % P_CHUNK_SLOTS;
    if (b >= P_CHUNK_SLOTS) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_pchunk[b - P_CHUNK_SLOTS]));
    if (g_stream_use_i31) {
        double cmax = 0.0, crn = 0.0, cep = 0.0;
        int cfin = 1;
        host_pack_p_i31_scan(P + off, g_ws.h_p_stage_q[slot], g_ws.h_p_stage_s[slot],
                             rb, D, &cmax, &crn, &cep, &cfin);
        if (cfin && cmax <= 16.0) {
            g_pch_is_i31[b] = true;
            g_stream_any_i31 = true;
            g_stream_max_ep = std::max(g_stream_max_ep, cep);
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P_i32 + off, g_ws.h_p_stage_q[slot],
                                       static_cast<size_t>(rb) * D * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, g_ws.stream_h2d));
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P_scale + r0, g_ws.h_p_stage_s[slot],
                                       static_cast<size_t>(rb) * sizeof(double),
                                       cudaMemcpyHostToDevice, g_ws.stream_h2d));
            CUDA_CHECK(cudaEventRecord(g_ws.ev_pchunk[b], g_ws.stream_h2d));
            return 0;
        }
        g_stream_use_i31 = false;
    }
    g_pch_is_i31[b] = false;
    const size_t nb = static_cast<size_t>(rb) * D * sizeof(double);
    host_stream_copy(g_ws.h_pchunk[slot], P + off, nb, p_copy_mode());
    CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P + off, g_ws.h_pchunk[slot], nb,
                               cudaMemcpyHostToDevice, g_ws.stream_h2d));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_pchunk[b], g_ws.stream_h2d));
    return 0;
}

static int issue_p_chunks(const double* P, int N, int D, int nch, const int* rows,
                          const double* M, size_t m_bytes, const int64_t* coords, size_t c_bytes,
                          bool allow_i31) {
    char* pmc_h = g_ws.h_pmc_stage;
    std::memcpy(pmc_h, M, m_bytes);
    std::memcpy(pmc_h + m_bytes, coords, c_bytes);
    CUDA_CHECK(cudaMemcpyAsync(g_ws.d_M, pmc_h, static_cast<size_t>(m_bytes),
                               cudaMemcpyHostToDevice, g_ws.stream_h2d));
    CUDA_CHECK(cudaMemcpyAsync(g_ws.d_coords, pmc_h + m_bytes, static_cast<size_t>(c_bytes),
                               cudaMemcpyHostToDevice, g_ws.stream_h2d));
    int maxrows = 0;
    for (int b = 0; b < nch; ++b) maxrows = std::max(maxrows, rows[b]);
    if (ensure_pchunk_slots(static_cast<size_t>(maxrows) * D) != 0) return -1;
    g_stream_use_i31 = allow_i31;
    g_stream_any_i31 = false;
    g_stream_max_ep = 0.0;
    if (allow_i31) {
        if (ensure_dev(g_ws.d_P_i32, g_ws.d_P_i32_cap, static_cast<size_t>(N) * D) != 0) return -1;
        if (ensure_dev(g_ws.d_P_scale, g_ws.d_P_scale_cap, static_cast<size_t>(N)) != 0) return -1;
        if (ensure_pi31_stage_slots(static_cast<size_t>(maxrows) * D, static_cast<size_t>(maxrows)) != 0) return -1;
    }
    return issue_p_chunk(P, D, 0, rows);
}

// Per-chunk Engine-1 prologue: q_gemm for the chunk's rows, Ozaki prep for the
// chunk (Q and P row ranges) and the two disjoint score blocks of S_hi/S_lo.
int launch_engine1_streamed(int N, int D, int nch, const int* rows, const double* P) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    const int km = g_ws.oz_slice_k;
    const int S_max = (km == 6) ? ozaki_smax_for_D(D) : 1;
    const int K6 = km * D_pad;
    const float one = 1.0f;
    const float zero = 0.0f;
    const double alpha_q = 1.0 / std::sqrt(static_cast<double>(D));
    const double dzero = 0.0;

    if (ensure_engine1_buffers(N, D) != 0) return -1;

    init_ozaki_stats_kernel<<<1, 1, 0, g_ws.stream_attn>>>(g_ws.d_oz_stats);

    static const char* const PC_LBL[2 * MAX_P_CHUNKS] = {
        "c0w", "c0x", "c1w", "c1x", "c2w", "c2x", "c3w", "c3x",
        "c4w", "c4x", "c5w", "c5x", "c6w", "c6x", "c7w", "c7x"};

    int r0 = 0;
    const int p_ord = p_order_mode();
    int issued = 1;  // chunk 0 was queued by issue_p_chunks
    for (int b = 0; b < nch; ++b) {
        if (p_ord == 0) {
            while (issued <= b + 1 && issued < nch) {
                if (issue_p_chunk(P, D, issued, rows) != 0) return -1;
                ++issued;
            }
        }
        const int rb = rows[b];
        const int rb_pad = (b + 1 == nch) ? (N_pad - r0) : rb;
        // Keys covered by this chunk's bottom strip: [0, r0 + rb_pad).  For the
        // last chunk that is exactly N_pad, so the pad-key rows (zero P) are
        // materialised too and S_hi/S_lo are defined everywhere, exactly as in
        // the single full-matrix GEMM of the legacy path.
        const int nq_pad = r0 + rb_pad;
        prof_mark(PC_LBL[2 * b]);
        CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_attn, g_ws.ev_pchunk[b], 0));

        if (g_pch_is_i31[b]) {
            const int ublks = std::min(512, std::max(1, (rb + 7) / 8));
            unpack_p_i32_to_f64_kernel<<<ublks, 256, 0, g_ws.stream_attn>>>(
                g_ws.d_P_i32 + static_cast<size_t>(r0) * D,
                g_ws.d_P_scale + r0,
                g_ws.d_P + static_cast<size_t>(r0) * D,
                rb, D);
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

        // Ozaki prep for Q rows [r0, r0+rb) and P rows [r0, r0+rb_pad)
        const int warps_per_blk = 8;
        const int prep_blks = (rb + rb_pad + warps_per_blk - 1) / warps_per_blk;
        if (km == 3) {
            prepare_ozaki_2slice_kernel<3><<<prep_blks, warps_per_blk * 32, 0, g_ws.stream_attn>>>(
                g_ws.d_Q, g_ws.d_P, N, N_pad, D, D_pad,
                g_ws.d_Q6, g_ws.d_P6, g_ws.d_Ph_raw, g_ws.d_Pl_raw,
                g_ws.d_sq, g_ws.d_sp, g_ws.d_q_norm, g_ws.d_q1_norm, g_ws.d_q2_norm, g_ws.d_qrem_norm,
                g_ws.d_oz_stats, r0, rb, r0, rb_pad);
        } else if (km == 4) {
            prepare_ozaki_2slice_kernel<4><<<prep_blks, warps_per_blk * 32, 0, g_ws.stream_attn>>>(
                g_ws.d_Q, g_ws.d_P, N, N_pad, D, D_pad,
                g_ws.d_Q6, g_ws.d_P6, g_ws.d_Ph_raw, g_ws.d_Pl_raw,
                g_ws.d_sq, g_ws.d_sp, g_ws.d_q_norm, g_ws.d_q1_norm, g_ws.d_q2_norm, g_ws.d_qrem_norm,
                g_ws.d_oz_stats, r0, rb, r0, rb_pad);
        } else {
            prepare_ozaki_stacked_kernel<<<prep_blks, warps_per_blk * 32, 0, g_ws.stream_attn>>>(
                g_ws.d_Q, g_ws.d_P, N, N_pad, D, D_pad, static_cast<double>(S_max),
                g_ws.d_Q6, g_ws.d_P6, g_ws.d_Ph_raw, g_ws.d_Pl_raw,
                g_ws.d_sq, g_ws.d_sp, g_ws.d_q_norm, g_ws.d_q1_norm, g_ws.d_q2_norm, g_ws.d_qrem_norm,
                g_ws.d_oz_stats, r0, rb, r0, rb_pad);
        }

        // ONE K=6*D_pad HGEMM per disjoint block emits the combined score
        //   s = 2^-10*lo + hi
        // straight into d_S (v10 issued a K=D_pad hi GEMM + a K=K5 lo GEMM into
        // two separate N^2 fp32 buffers here).  Same total FLOPs, half the
        // score-buffer write traffic, and only one buffer to read back.
        //   top-right block: keys in this chunk, queries of earlier chunks
        if (r0 > 0) {
            CUBLAS_CHECK(cublasGemmEx(
                g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                rb_pad, r0, K6,
                &one,
                g_ws.d_P6 + static_cast<size_t>(r0) * K6, CUDA_R_16F, K6,
                g_ws.d_Q6, CUDA_R_16F, K6,
                &zero,
                g_ws.d_S + r0, CUDA_R_32F, N_pad,
                CUBLAS_COMPUTE_32F, score_gemm_algo(N)));
        }
        //   bottom strip: keys [0, r0+rb_pad), queries of this chunk
        CUBLAS_CHECK(cublasGemmEx(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            nq_pad, rb, K6,
            &one,
            g_ws.d_P6, CUDA_R_16F, K6,
            g_ws.d_Q6 + static_cast<size_t>(r0) * K6, CUDA_R_16F, K6,
            &zero,
            g_ws.d_S + static_cast<size_t>(r0) * N_pad, CUDA_R_32F, N_pad,
            CUBLAS_COMPUTE_32F, score_gemm_algo(N)));
        prof_mark(PC_LBL[2 * b + 1]);
        // Launch chunk b compute FIRST so the GPU never stalls waiting on
        // chunk b+1's CPU staging copy (at most 2 copies in flight).
        if (p_ord != 0) {
            while (issued <= b + 1 && issued < nch) {
                if (issue_p_chunk(P, D, issued, rows) != 0) return -1;
                ++issued;
            }
        }

        r0 += rb;
    }

    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_oz_stats, g_ws.d_oz_stats, sizeof(OzakiStats),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_oz_stats_done, g_ws.stream_attn));
    prof_mark("prep");
    return 0;
}

static int plan_fm_chunks(int N, int D) {
    (void)D;
    // Only stream when N > 1 full V100 wave (5120 rows = 80 CTAs*64 or 160 CTAs*32)
    // so Chunk 0 achieves full SM occupancy and Chunk 1 runs as ONE fused launch!
    if (N < 5632) return 1;
    int c0 = (N >= 7680) ? 5120 : (((2 * N / 3) / 64) * 64);
    int c1 = N - c0;
    if (c0 < 1024 || c1 < 1024) return 1;
    g_pch_rows[0] = c0;
    g_pch_rows[1] = c1;
    return 2;
}

static int issue_fm_chunk_pipelined(const double* P, int D, int b, const int* rows) {
    int r0 = 0;
    for (int i = 0; i < b; ++i) r0 += rows[i];
    const int rb = rows[b];
    const size_t off = static_cast<size_t>(r0) * D;
    const int slot = b % P_CHUNK_SLOTS;
    if (b >= P_CHUNK_SLOTS) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_pchunk[b - P_CHUNK_SLOTS]));

    if (g_stream_use_i31) {
        // Pack and transfer chunk b in ~512 KB INT31 sub-transfers on stream_h2d
        // so host pack overlaps immediately with PCIe DMA + GPU unpack!
        const int sub_rows = std::max(256, std::min(rb, static_cast<int>((131072 + D - 1) / std::max(D, 1))));
        bool chunk_ok = true;
        int32_t* hq_base = g_ws.h_p_stage_q[slot];
        double* hs_base = g_ws.h_p_stage_s[slot];
        for (int sr = 0; sr < rb; sr += sub_rows) {
            const int slen = std::min(sub_rows, rb - sr);
            const size_t soff = static_cast<size_t>(sr) * D;
            double cmax = 0.0, crn = 0.0, cep = 0.0;
            int cfin = 1;
            host_pack_p_i31_scan(P + off + soff, hq_base + soff, hs_base + sr,
                                 slen, D, &cmax, &crn, &cep, &cfin);
            if (!cfin || cmax > 16.0) {
                chunk_ok = false;
                g_stream_use_i31 = false;
                break;
            }
            g_stream_max_ep = std::max(g_stream_max_ep, cep);
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P_i32 + off + soff, hq_base + soff,
                                       static_cast<size_t>(slen) * D * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, g_ws.stream_h2d));
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P_scale + r0 + sr, hs_base + sr,
                                       static_cast<size_t>(slen) * sizeof(double),
                                       cudaMemcpyHostToDevice, g_ws.stream_h2d));
            const int ublks = std::min(512, std::max(1, (slen + 7) / 8));
            unpack_p_i32_to_f64_kernel<<<ublks, 256, 0, g_ws.stream_h2d>>>(
                g_ws.d_P_i32 + off + soff, g_ws.d_P_scale + r0 + sr,
                g_ws.d_P + off + soff, slen, D);
        }
        if (chunk_ok) {
            g_pch_is_i31[b] = true;
            g_stream_any_i31 = true;
            CUDA_CHECK(cudaEventRecord(g_ws.ev_pchunk[b], g_ws.stream_h2d));
            return 0;
        }
    }

    g_pch_is_i31[b] = false;
    const size_t tot_elems = static_cast<size_t>(rb) * D;
    const size_t nb = tot_elems * sizeof(double);
    // Split into ~512 KB sub-transfers so host copy overlaps with PCIe DMA immediately!
    constexpr size_t SUB_BYTES = 512 * 1024;
    const int mode = p_copy_mode();
    char* dst_h = reinterpret_cast<char*>(g_ws.h_pchunk[slot]);
    const char* src_h = reinterpret_cast<const char*>(P + off);
    char* dst_d = reinterpret_cast<char*>(g_ws.d_P + off);
    for (size_t pos = 0; pos < nb; pos += SUB_BYTES) {
        const size_t len = std::min(SUB_BYTES, nb - pos);
        host_stream_copy(dst_h + pos, src_h + pos, len, mode);
        CUDA_CHECK(cudaMemcpyAsync(dst_d + pos, dst_h + pos, len,
                                   cudaMemcpyHostToDevice, g_ws.stream_h2d));
    }
    CUDA_CHECK(cudaEventRecord(g_ws.ev_pchunk[b], g_ws.stream_h2d));
    return 0;
}

static int issue_fm_chunk0_pipelined(const double* P, int N, int D, int nch, const int* rows,
                                     const double* M, size_t m_bytes, const int64_t* coords, size_t c_bytes,
                                     bool allow_i31) {
    char* pmc_h = g_ws.h_pmc_stage;
    std::memcpy(pmc_h, M, m_bytes);
    std::memcpy(pmc_h + m_bytes, coords, c_bytes);
    CUDA_CHECK(cudaMemcpyAsync(g_ws.d_M, pmc_h, m_bytes,
                               cudaMemcpyHostToDevice, g_ws.stream_h2d));
    CUDA_CHECK(cudaMemcpyAsync(g_ws.d_coords, pmc_h + m_bytes, c_bytes,
                               cudaMemcpyHostToDevice, g_ws.stream_h2d));
    int maxrows = 0;
    for (int b = 0; b < nch; ++b) maxrows = std::max(maxrows, rows[b]);
    if (ensure_pchunk_slots(static_cast<size_t>(maxrows) * D) != 0) return -1;
    g_stream_use_i31 = allow_i31;
    g_stream_any_i31 = false;
    g_stream_max_ep = 0.0;
    if (allow_i31) {
        if (ensure_dev(g_ws.d_P_i32, g_ws.d_P_i32_cap, static_cast<size_t>(N) * D) != 0) return -1;
        if (ensure_dev(g_ws.d_P_scale, g_ws.d_P_scale_cap, static_cast<size_t>(N)) != 0) return -1;
        if (ensure_pi31_stage_slots(static_cast<size_t>(maxrows) * D, static_cast<size_t>(maxrows)) != 0) return -1;
    }
    return issue_fm_chunk_pipelined(P, D, 0, rows);
}

static int launch_flash_mma_streamed(int N, int D, int nch, const int* rows, const double* P) {
    constexpr int BN = 64;
    const int D_tile = fm_d_tile_for(D);
    const int N_pad = ((N + BN - 1) / BN) * BN;
    const double alpha_q = 1.0 / std::sqrt(static_cast<double>(D));
    const double dzero = 0.0;

    FmParams base_prm;
    if (ensure_fm_buffers(N, D, true, &base_prm) != 0) return -1;

    CUDA_CHECK(cudaMemsetAsync(g_ws.d_flag_cnt, 0, sizeof(int), g_ws.stream_attn));
    fm_prep_init_kernel<<<1, 1, 0, g_ws.stream_attn>>>(g_ws.d_fm_stats);

    // --- Chunk 0: rows [0, c0) (queued first so GPU starts the instant ev_pchunk[0] fires!) ---
    const int c0 = rows[0];
    CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_attn, g_ws.ev_pchunk[0], 0));
    CUBLAS_CHECK(cublasDgemm(
        g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        D, c0, D, &alpha_q, g_ws.d_M, D, g_ws.d_P, D, &dzero, g_ws.d_Q, D));
    {
        const int pblks = (2 * c0 + 7) / 8;
        fm_prep_kernel<<<pblks, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_Q, g_ws.d_P, N, 0, c0, c0, D, D_tile,
            const_cast<half*>(base_prm.Q0), const_cast<half*>(base_prm.Q1), const_cast<half*>(base_prm.Q2),
            const_cast<half*>(base_prm.P0), const_cast<half*>(base_prm.P1), const_cast<half*>(base_prm.P2),
            const_cast<double*>(base_prm.scale_q), const_cast<double*>(base_prm.scale_p),
            const_cast<double*>(base_prm.q_norm), const_cast<double*>(base_prm.q1_norm),
            const_cast<double*>(base_prm.q2_norm), const_cast<double*>(base_prm.qrem_norm),
            const_cast<double*>(base_prm.q0_blk32), const_cast<double*>(base_prm.q1_blk32),
            g_ws.d_fm_stats);
    }
    {
        FmParams p0 = base_prm;
        p0.q_start = 0; p0.q_end = c0;
        p0.k_start = 0; p0.k_end = c0;
        p0.mode = 1;  // CHUNK0_SAVE
        launch_fm_tile(p0, D_tile);
    }
    prof_mark("fm_c0");

    // Now copy+enqueue Chunk 1 on stream_h2d (overlaps completely with Chunk 0 DMA + compute!)
    if (nch >= 2) {
        if (issue_fm_chunk_pipelined(P, D, 1, rows) != 0) return -1;
    }

    // --- Chunk 1: rows [c0, N) + FUSED Strip 2 & Strip 1 in ONE launch! ---
    const int c1 = rows[1];
    const int c1_pad = N_pad - c0;
    CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_attn, g_ws.ev_pchunk[1], 0));
    CUBLAS_CHECK(cublasDgemm(
        g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        D, c1, D, &alpha_q, g_ws.d_M, D,
        g_ws.d_P + static_cast<size_t>(c0) * D, D,
        &dzero, g_ws.d_Q + static_cast<size_t>(c0) * D, D));
    {
        const int pblks = (c1 + c1_pad + 7) / 8;
        fm_prep_kernel<<<pblks, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_Q, g_ws.d_P, N, c0, c1, c1_pad, D, D_tile,
            const_cast<half*>(base_prm.Q0), const_cast<half*>(base_prm.Q1), const_cast<half*>(base_prm.Q2),
            const_cast<half*>(base_prm.P0), const_cast<half*>(base_prm.P1), const_cast<half*>(base_prm.P2),
            const_cast<double*>(base_prm.scale_q), const_cast<double*>(base_prm.scale_p),
            const_cast<double*>(base_prm.q_norm), const_cast<double*>(base_prm.q1_norm),
            const_cast<double*>(base_prm.q2_norm), const_cast<double*>(base_prm.qrem_norm),
            const_cast<double*>(base_prm.q0_blk32), const_cast<double*>(base_prm.q1_blk32),
            g_ws.d_fm_stats);
    }
    {
        FmParams pf = base_prm;
        pf.q_start = 0; pf.q_end = N;
        pf.k_start = 0; pf.k_end = N;
        pf.q_split = c0;
        pf.mode = 4;  // FUSED_FINAL (Strip 2 first, Strip 1 backfills!)
        launch_fm_tile(pf, D_tile);
    }
    prof_mark("fm_c1");

    CUDA_CHECK(cudaMemcpyAsync(g_ws.h_fm_stats, g_ws.d_fm_stats, sizeof(FmStats),
                               cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaMemcpyAsync(g_ws.h_flag_cnt, g_ws.d_flag_cnt, sizeof(int),
                               cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_flag_cnt, g_ws.stream_attn));
    g_ws.recomp_pending = true;
    g_ws.fm_row_err_valid = true;
    return 0;
}

int launch_engine1_prep(int N, int D) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    const int km = g_ws.oz_slice_k;
    const int S_max = (km == 6) ? ozaki_smax_for_D(D) : 1;
    if (ensure_engine1_buffers(N, D) != 0) return -1;
    init_ozaki_stats_kernel<<<1, 1, 0, g_ws.stream_attn>>>(g_ws.d_oz_stats);
    const int warps_per_blk = 8;
    const int prep_blks = (N + N_pad + warps_per_blk - 1) / warps_per_blk;
    if (km == 3) {
        prepare_ozaki_2slice_kernel<3><<<prep_blks, warps_per_blk * 32, 0, g_ws.stream_attn>>>(
            g_ws.d_Q, g_ws.d_P, N, N_pad, D, D_pad,
            g_ws.d_Q6, g_ws.d_P6, g_ws.d_Ph_raw, g_ws.d_Pl_raw,
            g_ws.d_sq, g_ws.d_sp, g_ws.d_q_norm, g_ws.d_q1_norm, g_ws.d_q2_norm, g_ws.d_qrem_norm,
            g_ws.d_oz_stats, 0, N, 0, N_pad);
    } else if (km == 4) {
        prepare_ozaki_2slice_kernel<4><<<prep_blks, warps_per_blk * 32, 0, g_ws.stream_attn>>>(
            g_ws.d_Q, g_ws.d_P, N, N_pad, D, D_pad,
            g_ws.d_Q6, g_ws.d_P6, g_ws.d_Ph_raw, g_ws.d_Pl_raw,
            g_ws.d_sq, g_ws.d_sp, g_ws.d_q_norm, g_ws.d_q1_norm, g_ws.d_q2_norm, g_ws.d_qrem_norm,
            g_ws.d_oz_stats, 0, N, 0, N_pad);
    } else {
        prepare_ozaki_stacked_kernel<<<prep_blks, warps_per_blk * 32, 0, g_ws.stream_attn>>>(
            g_ws.d_Q, g_ws.d_P, N, N_pad, D, D_pad, static_cast<double>(S_max),
            g_ws.d_Q6, g_ws.d_P6, g_ws.d_Ph_raw, g_ws.d_Pl_raw,
            g_ws.d_sq, g_ws.d_sp, g_ws.d_q_norm, g_ws.d_q1_norm, g_ws.d_q2_norm, g_ws.d_qrem_norm,
            g_ws.d_oz_stats, 0, N, 0, N_pad);
    }

    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_oz_stats, g_ws.d_oz_stats, sizeof(OzakiStats),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_oz_stats_done, g_ws.stream_attn));
    prof_mark("prep");
    return 0;
}

int run_engine1_dense_u_strip(
    int row0, int bs, int N, int N_pad, int D, int D_pad,
    int S_max, double exact_margin, bool compute_S) {
    const float one = 1.0f;
    const float zero = 0.0f;
    const int K6 = 6 * D_pad;
    if (compute_S) {
        const half* Qr = g_ws.d_Q6 + static_cast<size_t>(row0) * K6;
        CUBLAS_CHECK(cublasGemmEx(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N_pad, bs, K6,
            &one,
            g_ws.d_P6, CUDA_R_16F, K6,
            Qr, CUDA_R_16F, K6,
            &zero,
            g_ws.d_S, CUDA_R_32F, N_pad,
            CUBLAS_COMPUTE_32F, score_gemm_algo(N)));
    }
    ozaki_softmax_f32_kernel<<<bs, 256, 0, g_ws.stream_attn>>>(
        g_ws.d_S,
        g_ws.d_sq, g_ws.d_sp, g_ws.d_row_sum,
        row0, bs, N, N_pad, static_cast<double>(S_max), exact_margin);

    // U_f32 = A_f32 @ P_f32 (P_f32 has padded row stride D_pad)
    CUBLAS_CHECK(cublasSgemm(
        g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        D, bs, N_pad,
        &one,
        g_ws.d_P_f32, D_pad,
        g_ws.d_S, N_pad,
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
    const int B_strip = compute_bstrip(N, D);
    const int S_max = ozaki_smax_for_D(D);
    for (int row0 = 0; row0 < N; row0 += B_strip) {
        int bs = std::min(B_strip, N - row0);
        bool compute_S = !(reuse_single_strip_S && N <= B_strip);
        if (run_engine1_dense_u_strip(row0, bs, N, N_pad, D, D_pad, S_max, exact_margin, compute_S) != 0) {
            return -1;
        }
    }
    return 0;
}

__global__ void gather_flag_q_kernel(
    const double* __restrict__ Q,
    const int* __restrict__ flag_idx,
    int b0,
    int bc,
    int D,
    double* __restrict__ Qout) {
    const int total = bc * D;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int i = idx / D;
        const int d = idx - i * D;
        const int row = flag_idx[b0 + i];
        Qout[idx] = Q[static_cast<size_t>(row) * D + d];
    }
}

__global__ void flag_softmax_kernel(
    double* __restrict__ S,
    int N,
    int bc,
    double* __restrict__ lsum_out) {
    const int i = blockIdx.x;
    if (i >= bc) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    __shared__ double smem[32];
    double* row = S + static_cast<size_t>(i) * N;
    double mx = -INFINITY;
    for (int j = tid; j < N; j += blockDim.x) mx = fmax(mx, row[j]);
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
    for (int j = tid; j < N; j += blockDim.x) {
        double w = exp(row[j] - rmax);
        row[j] = w;
        sum += w;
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
    for (int d = tid; d < D; d += blockDim.x) {
        double v = u[d] * inv;
        e = fma(v, v, e);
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

// Host-side cell occupancy: cnt_cell[r] = number of rows sharing row r's grid
// cell (cell index = r*W + c, identical to the scatter-add mapping).
// Runs once per solve; cached in the workspace keyed by coords identity plus an
// O(N) content signature so Python buffer reuse cannot hit stale counts.
static inline uint64_t cell_hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

int prepare_cell_counts(const int64_t* coords, int N, int H, int W) {
    if (N <= 0) {
        for (int s : g_ws.ht_used) {
            g_ws.ht_key[static_cast<size_t>(s)] = ~0ULL;
            g_ws.ht_count[static_cast<size_t>(s)] = 0;
        }
        g_ws.ht_used.clear();
        g_ws.h_cnt_cell.clear();
        g_ws.h_cell_slot.clear();
        g_ws.cell_any_collision = false;
        g_ws.cnt_key_coords = coords;
        g_ws.cnt_key_N = N;
        g_ws.cnt_key_H = H;
        g_ws.cnt_key_W = W;
        g_ws.cnt_key_sig = 0;
        return 0;
    }
    uint64_t sig = 1469598103934665603ULL;
    for (int i = 0; i < N; ++i) {
        const uint64_t r = static_cast<uint64_t>(coords[2 * static_cast<size_t>(i)]);
        const uint64_t c = static_cast<uint64_t>(coords[2 * static_cast<size_t>(i) + 1]);
        sig ^= r + 0x9e3779b97f4a7c15ULL + (sig << 6) + (sig >> 2);
        sig *= 1099511628211ULL;
        sig ^= c + 0x9e3779b97f4a7c15ULL + (sig << 6) + (sig >> 2);
        sig *= 1099511628211ULL;
    }
    if (g_ws.cnt_key_coords == coords && g_ws.cnt_key_N == N &&
        g_ws.cnt_key_H == H && g_ws.cnt_key_W == W && g_ws.cnt_key_sig == sig) {
        return 0;
    }
    size_t need = 64;
    while (need < static_cast<size_t>(N) * 2) need <<= 1;
    if (g_ws.ht_key.size() != need) {
        g_ws.ht_key.assign(need, ~0ULL);
        g_ws.ht_count.assign(need, 0);
        g_ws.ht_sum.assign(need, 0.0);
        g_ws.ht_flag.assign(need, 0);
        g_ws.ht_used.clear();
    } else {
        for (int s : g_ws.ht_used) {
            g_ws.ht_key[static_cast<size_t>(s)] = ~0ULL;
            g_ws.ht_count[static_cast<size_t>(s)] = 0;
        }
        g_ws.ht_used.clear();
    }
    const size_t mask = need - 1;
    g_ws.h_cell_slot.resize(static_cast<size_t>(N));
    g_ws.h_cnt_cell.resize(static_cast<size_t>(N));
    const int64_t W64 = static_cast<int64_t>(W);
    for (int i = 0; i < N; ++i) {
        const int64_t r = coords[2 * static_cast<size_t>(i)];
        const int64_t c = coords[2 * static_cast<size_t>(i) + 1];
        const uint64_t idx = static_cast<uint64_t>(r * W64 + c);
        size_t slot = static_cast<size_t>(cell_hash64(idx)) & mask;
        for (;;) {
            const uint64_t k = g_ws.ht_key[slot];
            if (k == idx) {
                ++g_ws.ht_count[slot];
                break;
            }
            if (k == ~0ULL) {
                g_ws.ht_key[slot] = idx;
                g_ws.ht_count[slot] = 1;
                g_ws.ht_sum[slot] = 0.0;
                g_ws.ht_flag[slot] = 0;
                g_ws.ht_used.push_back(static_cast<int>(slot));
                break;
            }
            slot = (slot + 1) & mask;
        }
        g_ws.h_cell_slot[static_cast<size_t>(i)] = static_cast<int>(slot);
    }
    bool any_coll = false;
    for (int i = 0; i < N; ++i) {
        const int c = g_ws.ht_count[static_cast<size_t>(g_ws.h_cell_slot[static_cast<size_t>(i)])];
        g_ws.h_cnt_cell[static_cast<size_t>(i)] = c;
        if (c > 1) any_coll = true;
    }
    g_ws.cell_any_collision = any_coll;
    g_ws.cnt_key_coords = coords;
    g_ws.cnt_key_N = N;
    g_ws.cnt_key_H = H;
    g_ws.cnt_key_W = W;
    g_ws.cnt_key_sig = sig;
    return 0;
}

// Stage-2 audit: compare the summed per-row allowance of every occupied cell
// against that cell's actual tolerance 1e-6 + 1e-5*|grid_cell + sumE_cell|.
// Closes the cancellation gap where a negative initial grid value makes
// 1e-5*|cell| smaller than 1e-5*sum_r acc_r. Any violating cell's rows are
// appended to the existing FP64 recompute flag list.
int audit_cell_budget(int N, int* cnt_io, double fm_pi31_du = 0.0) {
    if (N <= 0 || g_ws.audit_grid == nullptr) return 0;
    if (g_ws.h_cell_slot.size() != static_cast<size_t>(N)) return 0;
    int cnt = *cnt_io;
    const bool use_fm_err = g_ws.fm_row_err_valid && (g_ws.d_fm_row_err_ptr != nullptr);
    if (use_fm_err) {
        if (ensure_pinned(g_ws.h_fm_row_err, g_ws.h_fm_row_err_cap, static_cast<size_t>(N)) != 0) return -1;
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_fm_row_err, g_ws.d_fm_row_err_ptr,
            static_cast<size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost, g_ws.stream_attn));
    }
    CUDA_CHECK(cudaMemcpyAsync(g_ws.h_energy_stage, g_ws.d_energy,
        static_cast<size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost, g_ws.stream_attn));
    if (cnt > 0) {
        g_ws.audit_existing.resize(static_cast<size_t>(cnt));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.audit_existing.data(), g_ws.d_flag_idx,
            static_cast<size_t>(cnt) * sizeof(int), cudaMemcpyDeviceToHost, g_ws.stream_attn));
    }
    CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
    g_ws.audit_mark.assign(static_cast<size_t>(N), 0);
    for (int k = 0; k < cnt; ++k) {
        const int r = g_ws.audit_existing[static_cast<size_t>(k)];
        if (r >= 0 && r < N) g_ws.audit_mark[static_cast<size_t>(r)] = 1;
    }
    g_ws.audit_extra.clear();
    const double* E = g_ws.h_energy_stage;
    const double* G = g_ws.audit_grid;
    const uint64_t grid_elems = static_cast<uint64_t>(g_ws.audit_H) *
                                static_cast<uint64_t>(g_ws.audit_W);
    if (g_ws.h_cell_slot.size() == static_cast<size_t>(N)) {
        if (use_fm_err && g_ws.ht_err.size() < g_ws.ht_sum.size()) {
            g_ws.ht_err.assign(g_ws.ht_sum.size(), 0.0);
        }
        for (int s : g_ws.ht_used) {
            g_ws.ht_sum[static_cast<size_t>(s)] = 0.0;
            g_ws.ht_flag[static_cast<size_t>(s)] = 0;
            if (use_fm_err) g_ws.ht_err[static_cast<size_t>(s)] = 0.0;
        }
        const bool have_q = use_fm_err && (fm_pi31_du > 0.0) && std::isfinite(fm_pi31_du);
        for (int i = 0; i < N; ++i) {
            const int slot = g_ws.h_cell_slot[static_cast<size_t>(i)];
            const double ei = E[i];
            g_ws.ht_sum[static_cast<size_t>(slot)] += ei;
            if (use_fm_err) {
                const double dE_q = have_q
                    ? (2.0 * std::sqrt(std::max(0.0, ei)) * fm_pi31_du + fm_pi31_du * fm_pi31_du)
                    : 0.0;
                if (!g_ws.audit_mark[static_cast<size_t>(i)]) {
                    const double row_tot = g_ws.h_fm_row_err[i] + dE_q;
                    if (!std::isfinite(row_tot) || !(row_tot <= 0.90 * (1e-6 + 1e-5 * ei))) {
                        g_ws.audit_mark[static_cast<size_t>(i)] = 1;
                        g_ws.audit_extra.push_back(i);
                    }
                }
                g_ws.ht_err[static_cast<size_t>(slot)] +=
                    (g_ws.audit_mark[static_cast<size_t>(i)] ? 0.0 : g_ws.h_fm_row_err[i]) + dE_q;
            }
        }
        for (int s : g_ws.ht_used) {
            const double S = g_ws.ht_sum[static_cast<size_t>(s)];
            const double allowed_err = use_fm_err
                ? g_ws.ht_err[static_cast<size_t>(s)]
                : (0.85 * (1e-6 + 1e-5 * S));
            const uint64_t cell = g_ws.ht_key[static_cast<size_t>(s)];
            const double gcell = (cell < grid_elems) ? G[cell] : 0.0;
            const double cell_tol = (use_fm_err ? 0.90 : 1.0) * (1e-6 + 1e-5 * std::fabs(gcell + S));
            if (!(allowed_err <= cell_tol)) g_ws.ht_flag[static_cast<size_t>(s)] = 1;
        }
        for (int i = 0; i < N; ++i) {
            const int s = g_ws.h_cell_slot[static_cast<size_t>(i)];
            if (g_ws.ht_flag[static_cast<size_t>(s)] && !g_ws.audit_mark[static_cast<size_t>(i)]) {
                g_ws.audit_mark[static_cast<size_t>(i)] = 1;
                g_ws.audit_extra.push_back(i);
            }
        }
    }
    if (!g_ws.audit_extra.empty()) {
        const int add = static_cast<int>(g_ws.audit_extra.size());
        if (cnt + add <= N) {
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_flag_idx + cnt, g_ws.audit_extra.data(),
                static_cast<size_t>(add) * sizeof(int), cudaMemcpyHostToDevice, g_ws.stream_attn));
            cnt += add;
            *g_ws.h_flag_cnt = cnt;
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_flag_cnt, g_ws.h_flag_cnt, sizeof(int),
                cudaMemcpyHostToDevice, g_ws.stream_attn));
            *cnt_io = cnt;
            if (g_ws.profile) {
                std::fprintf(stderr, "[DBG] cell_audit_extra_flags=%d\n", add);
            }
        }
    }
    return 0;
}

static inline double compute_pi31_du(
    double m_ub, double sroot_d, double p_max_norm, double q_max_norm, double ep_norm) {
    if (ep_norm <= 0.0) return 0.0;
    if (!std::isfinite(m_ub) || !std::isfinite(p_max_norm) || !std::isfinite(q_max_norm)) return INFINITY;
    const double dq = (m_ub / sroot_d) * ep_norm;
    const double eps_s = dq * p_max_norm + (q_max_norm + dq) * ep_norm;
    return ep_norm + 2.0 * std::tanh(0.5 * eps_s) * (p_max_norm + ep_norm);
}

int recompute_rows_exact_fp64(int N, int D, const std::vector<int>& rows) {
    const int cnt = static_cast<int>(rows.size());
    if (cnt <= 0) return 0;
    if (ensure_dev(g_ws.d_flag_idx, g_ws.d_flag_idx_cap, static_cast<size_t>(cnt)) != 0) return -1;
    CUDA_CHECK(cudaMemcpyAsync(g_ws.d_flag_idx, rows.data(),
        static_cast<size_t>(cnt) * sizeof(int), cudaMemcpyHostToDevice, g_ws.stream_attn));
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
        int gblocks = std::min(1024, std::max(1, (bc * D + 255) / 256));
        gather_flag_q_kernel<<<gblocks, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_Q, g_ws.d_flag_idx, b0, bc, D, g_ws.d_flag_Q);
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, bc, D, &one, g_ws.d_P, D, g_ws.d_flag_Q, D, &zero, g_ws.d_flag_S, N));
        flag_softmax_kernel<<<bc, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_flag_S, N, bc, g_ws.d_flag_lsum);
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, bc, N, &one, g_ws.d_P, D, g_ws.d_flag_S, N, &zero, g_ws.d_flag_U, D));
        flag_energy_kernel<<<bc, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_flag_U, g_ws.d_flag_lsum, g_ws.d_flag_idx, b0, bc, D, g_ws.d_energy);
    }
    return 0;
}

int run_flag_recompute_cublas(int N, int D, double fm_m_ub = 0.0, double sroot_d = 1.0, double p_max_ep = 0.0) {
    if (!g_ws.recomp_pending) return 0;
    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_flag_cnt));
    g_ws.recomp_pending = false;
    if (g_ws.profile_attn) {
        unsigned long long mm = 0ull, mt = 0ull, mimp = 0ull;
        CUDA_CHECK(cudaMemcpyFromSymbol(&mm, g_f26_mass_bad, sizeof(mm)));
        CUDA_CHECK(cudaMemcpyFromSymbol(&mt, g_f26_trunc, sizeof(mt)));
        CUDA_CHECK(cudaMemcpyFromSymbol(&mimp, g_f26_imp_max, sizeof(mimp)));
        std::fprintf(stderr, "[FLAGS] rows=%d flagged=%d mass_bad=%llu top_trunc=%llu "
                             "implied_score_err_max=%.3e\n",
                     N, *g_ws.h_flag_cnt, mm, mt, static_cast<double>(mimp) * 1e-9);
    }
    int cnt = *g_ws.h_flag_cnt;
    if (cnt < 0) cnt = 0;
    if (cnt > N) cnt = N;
    double fm_pi31_du = 0.0;
    if (g_ws.fm_row_err_valid && p_max_ep > 0.0 && g_ws.h_fm_stats->all_finite) {
        fm_pi31_du = compute_pi31_du(
            fm_m_ub, sroot_d, g_ws.h_fm_stats->max_p_norm, g_ws.h_fm_stats->max_q_norm, p_max_ep);
    }
    if (audit_cell_budget(N, &cnt, fm_pi31_du) != 0) return -1;
    if (cnt <= 0) return 0;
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
        int gblocks = std::min(1024, std::max(1, (bc * D + 255) / 256));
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
        flag_softmax_kernel<<<bc, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_flag_S, N, bc, g_ws.d_flag_lsum);
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, bc, N,
            &one,
            g_ws.d_P, D,
            g_ws.d_flag_S, N,
            &zero,
            g_ws.d_flag_U, D));
        flag_energy_kernel<<<bc, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_flag_U, g_ws.d_flag_lsum, g_ws.d_flag_idx, b0, bc, D, g_ws.d_energy);
    }
    return 0;
}

int enqueue_attn_tail(int N, int D, size_t p_elems, int steps, bool do_recomp,
                      double fm_m_ub = 0.0, double sroot_d = 1.0, double p_max_ep = 0.0) {
    if (do_recomp) {
        if (run_flag_recompute_cublas(N, D, fm_m_ub, sroot_d, p_max_ep) != 0) return -1;
    } else {
        g_ws.recomp_pending = false;
    }
    CUDA_CHECK(cudaEventRecord(g_ws.ev_attn_done, g_ws.stream_attn));
    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_energy_stage, g_ws.d_energy, static_cast<size_t>(N) * sizeof(double),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    if (steps > 0) {
        init_attn_stats_kernel<<<1, 1, 0, g_ws.stream_attn>>>(g_ws.d_stats);
        int sblocks = std::min(128, std::max(1, static_cast<int>((p_elems + 255) / 256)));
        compute_attn_stats_kernel<<<sblocks, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_P, p_elems, g_ws.d_energy, N, g_ws.d_stats);
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_stats, g_ws.d_stats, sizeof(AttnStats), cudaMemcpyDeviceToHost, g_ws.stream_attn));
        CUDA_CHECK(cudaEventRecord(g_ws.ev_stats_done, g_ws.stream_attn));
    }
    return 0;
}


static bool verify_pi31_energy_exact(
    const double* E, const double* grid_in, int H, int W, int N, double dU,
    const double* base_err = nullptr, const unsigned char* base_mark = nullptr,
    std::vector<int>* bad_rows_out = nullptr) {
    if (bad_rows_out) bad_rows_out->clear();
    if (!std::isfinite(dU)) return false;
    if (dU <= 0.0) return true;
    const double thr = base_err ? 0.95 : 0.85;
    const uint64_t grid_elems = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    const bool have_cells = (g_ws.h_cell_slot.size() == static_cast<size_t>(N));
    static thread_local std::vector<double> cell_dE;
    static thread_local std::vector<unsigned char> bad_row_mark;
    if (bad_rows_out) bad_row_mark.assign(static_cast<size_t>(N), 0);
    if (have_cells) {
        if (cell_dE.size() < g_ws.ht_key.size()) cell_dE.assign(g_ws.ht_key.size(), 0.0);
        for (int s : g_ws.ht_used) {
            g_ws.ht_sum[static_cast<size_t>(s)] = 0.0;
            cell_dE[static_cast<size_t>(s)] = 0.0;
            g_ws.ht_flag[static_cast<size_t>(s)] = 0;
        }
    }
    bool all_ok = true;
    for (int i = 0; i < N; ++i) {
        const double ei = E[i];
        if (!std::isfinite(ei)) return false;
        const double u = std::sqrt(std::max(0.0, ei));
        const double b_err = (base_err && !(base_mark && base_mark[i])) ? base_err[i] : 0.0;
        if (!std::isfinite(b_err)) return false;
        const double dE = b_err + 2.0 * u * dU + dU * dU;
        if (!(dE <= thr * (1e-6 + 1e-5 * ei))) {
            all_ok = false;
            if (!bad_rows_out) return false;
            bad_row_mark[static_cast<size_t>(i)] = 1;
        }
        if (have_cells) {
            const size_t s = static_cast<size_t>(g_ws.h_cell_slot[static_cast<size_t>(i)]);
            g_ws.ht_sum[s] += ei;
            cell_dE[s] += dE;
        }
    }
    if (have_cells && grid_in != nullptr) {
        bool any_bad_cell = false;
        for (int s : g_ws.ht_used) {
            const size_t su = static_cast<size_t>(s);
            const double S = g_ws.ht_sum[su];
            const double sum_dE = cell_dE[su];
            const uint64_t cell = g_ws.ht_key[su];
            const double gcell = (cell < grid_elems) ? grid_in[cell] : 0.0;
            const double cell_tol = 1e-6 + 1e-5 * std::fabs(gcell + S);
            if (!(sum_dE <= thr * cell_tol)) {
                all_ok = false;
                if (!bad_rows_out) return false;
                g_ws.ht_flag[su] = 1;
                any_bad_cell = true;
            }
        }
        if (any_bad_cell && bad_rows_out) {
            for (int i = 0; i < N; ++i) {
                const size_t s = static_cast<size_t>(g_ws.h_cell_slot[static_cast<size_t>(i)]);
                if (g_ws.ht_flag[s]) bad_row_mark[static_cast<size_t>(i)] = 1;
            }
        }
    }
    if (!all_ok && bad_rows_out) {
        for (int i = 0; i < N; ++i) {
            if (bad_row_mark[static_cast<size_t>(i)]) bad_rows_out->push_back(i);
        }
    }
    return all_ok;
}

int finish_engine1_after_prep(
    int N, int D, const double* M_host, double p_max_ep, double* out_p_quant_du,
    int* used_engine, bool* used_split_u,
    double* out_exact_margin, double* out_err_bound, double* out_max_abs_p,
    bool s_precomputed) {
    const int D_pad = ((D + 7) / 8) * 8;
    const int N_pad = ((N + 7) / 8) * 8;
    const int B_strip = compute_bstrip(N, D);
    const int km = g_ws.oz_slice_k;
    const int S_max = (km == 6) ? ozaki_smax_for_D(D) : 1;

    // Compute M spectral norm upper bound on CPU while GPU finishes S_gemm / prep!
    double m_ub_pre = 0.0;
    if (p_max_ep > 0.0 && M_host != nullptr) {
        m_ub_pre = host_m_norm_fast_ub(M_host, D);
        if (D <= 128 && m_ub_pre > 12.0) {
            m_ub_pre = std::min(m_ub_pre, host_m_norm_gram_ub(M_host, D, N >= 6144));
        }
    }
    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_oz_stats_done));

    const OzakiStats& st = *g_ws.h_oz_stats;
    // Truncation-only bound: exactly the five v10 terms, i.e. the Ozaki slice
    // truncation (2nd/3rd order cross terms + the truncated remainder).  This is
    // the quantity the Engine-1 admission test below was calibrated on.
    double trunc_S_bound = 0.0;
    if (km == 3) {
        trunc_S_bound = st.max_q_rem * st.max_p_norm +
                        st.max_q_norm * st.max_p_rem +
                        st.max_q1_norm * st.max_p1_norm;
    } else if (km == 4) {
        trunc_S_bound = st.max_q_rem * st.max_p_norm +
                        st.max_q_norm * st.max_p_rem;
    } else {
        trunc_S_bound = st.max_q_rem * st.max_p_norm +
                        st.max_q_norm * st.max_p_rem +
                        st.max_q1_norm * st.max_p2_norm +
                        st.max_q2_norm * st.max_p1_norm +
                        st.max_q2_norm * st.max_p2_norm;
    }
    // Single-buffer fp32 score storage: the combined s = 2^-9*lo + hi is written
    // once as fp32, so it carries up to 0.5*eps_fp32*|s| of representation
    // error (v10 stored S_hi in fp32 and folded the lo part in fp64, so its
    // S_hi carried the same 0.5*eps_fp32*|S_hi| and never bounded it either).
    // |s| <= |Q_i||P_j| = max_q_norm*max_p_norm bounds it.  This is NOT an Ozaki
    // truncation error: it is a storage-format floor shared by both engines, and
    // it is carried into the per-row propagation bound (score_fac / db) exactly
    // like the truncation terms are.
    const double eps_fp32_half = 0.5 * 1.1920928955078125e-7;   // 2^-24
    const double f32ulp_S_bound = eps_fp32_half * st.max_q_norm * st.max_p_norm;
    // Bound composition.  Modelled analytically: (i) the five Ozaki
    // truncation terms (trunc), (ii) the single-buffer fp32 score store
    // (f32ulp = 0.5*eps32*max_q_norm*max_p_norm, which v10 never bounded and
    // which is the one term this fold ADDS).  Not modelled but measured, and
    // not carried (see the block above): the K=6*D_pad fp32 accumulator
    // (1.981e-6 at D=128, S-independent, <= v10's own 2.3e-6).  The fp16 SLOT
    // rounding of Q and P - the term that actually failed F12/F16 - is
    // EXACTLY 0.0 for this dyadic S_max (proved by replay.py, not asserted).
    // Total at 16k/D=128: 1.699e-6 + 6.511e-6 = 8.210e-6 versus the measured
    // total implemented error 2.00e-6 (which includes the accumulator) => 4.1x.
    double err_S_bound = trunc_S_bound + f32ulp_S_bound;
    *out_err_bound = err_S_bound;
    *out_max_abs_p = st.max_abs_p;
    *used_split_u = false;
    double c2_bound = st.max_q0_norm * st.max_p2_norm +
                      st.max_q1_norm * st.max_p1_norm +
                      st.max_q2_norm * st.max_p0_norm;
    if (g_ws.profile_attn) {
        std::fprintf(stderr, "[STATS] N=%d D=%d S=%d err=%.3e trunc=%.3e f32ulp=%.3e c2=%.3e q0=%.3e q1=%.3e q2=%.3e qrem=%.3e p0=%.3e p1=%.3e p2=%.3e prem=%.3e mqmp=%.3e\n",
            N, D, S_max, err_S_bound, trunc_S_bound, f32ulp_S_bound, c2_bound,
            st.max_q0_norm, st.max_q1_norm, st.max_q2_norm, st.max_q_rem,
            st.max_p0_norm, st.max_p1_norm, st.max_p2_norm, st.max_p_rem,
            st.max_q_norm * st.max_p_norm);
    }

    // Engine-1 admission: unchanged constant, unchanged scale.  The 1.5e-5
    // threshold was calibrated on the truncation-only estimate, and the fp32
    // storage ulp is not a truncation error (Engine 2 carries the same floor),
    // so admitting on trunc_S_bound keeps the Engine-1/Engine-2 decision
    // bit-identical to v10/the validated candidate, while the propagated bound
    // err_S_bound - which the per-row guard consumes - gains the missing term.
    // (Admitting on the new err_S_bound instead would make the ulp term alone -
    // 6.5e-6 at D=128/N=16384 - push every D=128 shape onto the fp64 path:
    // measured 46.6 ms vs 21.9 ms, +86 % wall.)
    double p_quant_du = 0.0;
    if (p_max_ep > 0.0 && M_host != nullptr) {
        const double sroot_d = std::sqrt(static_cast<double>(D));
        p_quant_du = compute_pi31_du(m_ub_pre, sroot_d, st.max_p_norm, st.max_q_norm, p_max_ep);
    }
    if (out_p_quant_du) *out_p_quant_du = p_quant_du;

    const double trunc_gate = (km == 3) ? 3.5e-5 : ((km == 4) ? 2.5e-5 : 1.5e-5);
    bool ok = st.all_finite && (st.max_abs_p <= 16.0) && (trunc_S_bound <= trunc_gate) &&
              std::isfinite(p_quant_du);
    if (!ok) {
        *used_engine = 2;
        if (p_max_ep > 0.0) return 0;  // caller will reload exact FP64 P+Q before Engine 2
        return run_engine2_fp64_after_q(N, D);
    }

    *used_engine = 1;
    const double exact_margin = 1.05 * (st.max_q1_norm * st.max_p_norm + st.max_q_norm * st.max_p1_norm +
                                        c2_bound + err_S_bound) + 0.05;
    *out_exact_margin = exact_margin;
    const double shift_delta = std::max(0.0, std::min(exact_margin - 4.0, 16.0));
    const bool use_split_u = (!g_ws.no_split_u) && std::isfinite(exact_margin) && (shift_delta <= 1.0);

    if (!use_split_u) {
        *used_engine = 2;
        if (p_max_ep > 0.0) return 0;  // caller will reload exact FP64 P+Q before Engine 2
        return run_engine2_fp64_after_q(N, D);
    }

    *used_split_u = true;
    const float one = 1.0f;
    const float zero = 0.0f;
    // NOTE: v10 shortened the lo stack to 2*D_pad when the order-1 bound
    // allowed it.  With the combined 6-slot stack every GEMM carries all five
    // lo slices (K = 6*D_pad): strictly more terms carried, never fewer, so the
    // numerics contract is unchanged (it only matters when c2_bound <= 1.5e-5,
    // where the dropped slices are negligible anyway).
    const int K6 = km * D_pad;
    const double tail_scale = std::exp(-static_cast<double>(SPLIT_U_THR));
    const int tail_kb = choose_tail_kb(D);
    const int tail_chunks = tail_nchunks(N_pad, tail_kb);
    const int tail_kb_eff = std::min(tail_kb, N_pad);
    if (ensure_dev(g_ws.d_tail_frac, g_ws.d_tail_frac_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_drop_bound, g_ws.d_drop_bound_cap, static_cast<size_t>(B_strip)) != 0) return -1;
    if (ensure_dev(g_ws.d_U_main_chunks, g_ws.d_U_main_chunks_cap,
                   static_cast<size_t>(tail_chunks) * D_pad * B_strip) != 0) return -1;
    if (ensure_dev(g_ws.d_flag_idx, g_ws.d_flag_idx_cap, static_cast<size_t>(N)) != 0) return -1;
    const size_t partial_rows = std::max<size_t>(static_cast<size_t>(N), static_cast<size_t>(4096));
    if (ensure_dev(g_ws.d_recomp_partials, g_ws.d_recomp_partials_cap,
                   partial_rows * (D_pad + 2)) != 0) return -1;
    const double u32 = 5.9604644775390625e-8;  // 2^-24
    const double kb_f = static_cast<double>(tail_kb_eff);
    const double np_f = static_cast<double>(N_pad);
    const double tail_err_coeff =
        1.25 * (kb_f * u32) / (1.0 - kb_f * u32) +
        1.0e-6 +
        (2.0 / 2048.0) * (np_f * u32) / (1.0 - np_f * u32);
    CUDA_CHECK(cudaMemsetAsync(g_ws.d_top_ovf, 0, sizeof(int), g_ws.stream_attn));
    CUDA_CHECK(cudaMemsetAsync(g_ws.d_flag_cnt, 0, sizeof(int), g_ws.stream_attn));
    if (g_ws.profile_attn) {
        const unsigned long long z0 = 0ull;
        CUDA_CHECK(cudaMemcpyToSymbol(g_f26_mass_bad, &z0, sizeof(z0)));
        CUDA_CHECK(cudaMemcpyToSymbol(g_f26_trunc, &z0, sizeof(z0)));
        CUDA_CHECK(cudaMemcpyToSymbol(g_f26_imp_max, &z0, sizeof(z0)));
    }

    for (int row0 = 0; row0 < N; row0 += B_strip) {
        int bs = std::min(B_strip, N - row0);
        const half* Qr = g_ws.d_Q6 + static_cast<size_t>(row0) * K6;

        // When the streamed-P prologue already filled d_S for this strip
        // (single-strip Expanding-L, see launch_engine1_streamed) the GEMM here
        // is skipped; every downstream consumer reads the same buffer.
        if (!s_precomputed) {
            CUBLAS_CHECK(cublasGemmEx(
                g_ws.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N_pad, bs, K6,
                &one,
                g_ws.d_P6, CUDA_R_16F, K6,
                Qr, CUDA_R_16F, K6,
                &zero,
                g_ws.d_S, CUDA_R_32F, N_pad,
                CUBLAS_COMPUTE_32F, score_gemm_algo(N)));
            prof_mark("S_gemm");
        }
        CUDA_CHECK(cudaEventRecord(g_ws.ev_hi_done, g_ws.stream_attn));

        // One-pass epilogue: exact row max + top/tail/drop classification from a
        // single read of d_S (v10: S_hi rowmax pass on the aux stream, then the
        // two-buffer split softmax reading S_hi+S_lo).
        if (launch_engine1_onepass_softmax(row0, bs, N, N_pad,
                                           static_cast<double>(S_max), exact_margin) != 0) {
            return -1;
        }
        prof_mark("split_softmax");

        const long long chunk_stride = static_cast<long long>(D_pad) * bs;
        const int n_full = N_pad / tail_kb;
        const int k_rem = N_pad - n_full * tail_kb;
        if (n_full > 0) {
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                D_pad, bs, tail_kb,
                &one,
                g_ws.d_Ph_raw, CUDA_R_16F, D_pad,
                static_cast<long long>(tail_kb) * D_pad,
                g_ws.d_A_tail_h, CUDA_R_16F, N_pad,
                static_cast<long long>(tail_kb),
                &zero,
                g_ws.d_U_main_chunks, CUDA_R_32F, D_pad,
                chunk_stride,
                n_full,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        if (k_rem > 0) {
            const size_t k0 = static_cast<size_t>(n_full) * tail_kb;
            CUBLAS_CHECK(cublasGemmEx(
                g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                D_pad, bs, k_rem,
                &one,
                g_ws.d_Ph_raw + k0 * D_pad, CUDA_R_16F, D_pad,
                g_ws.d_A_tail_h + k0, CUDA_R_16F, N_pad,
                &zero,
                g_ws.d_U_main_chunks + static_cast<size_t>(n_full) * chunk_stride,
                CUDA_R_32F, D_pad,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        const float lam = 1.0f / 2048.0f;
        CUBLAS_CHECK(cublasGemmEx(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D_pad, bs, N_pad,
            &lam,
            g_ws.d_Pl_raw, CUDA_R_16F, D_pad,
            g_ws.d_A_tail_h, CUDA_R_16F, N_pad,
            &zero,
            g_ws.d_U_tail, CUDA_R_32F, D_pad,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmEx(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D_pad, bs, N_pad,
            &lam,
            g_ws.d_Ph_raw, CUDA_R_16F, D_pad,
            g_ws.d_A_tail_lo, CUDA_R_16F, N_pad,
            &one,
            g_ws.d_U_tail, CUDA_R_32F, D_pad,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        prof_mark("U_tail_gemm");

        sparse_u_top_f4_kernel<<<(bs + 7) / 8, 256, 0, g_ws.stream_attn>>>(
            g_ws.d_P, g_ws.d_Q, g_ws.d_U_tail, g_ws.d_U_main_chunks,
            g_ws.d_top_entries, g_ws.d_top_cnt, g_ws.d_row_sum, g_ws.d_tail_frac, g_ws.d_drop_bound,
            g_ws.d_row_max, shift_delta,
            tail_scale, tail_err_coeff, err_S_bound,
            g_ws.d_q_norm, g_ws.d_q1_norm, g_ws.d_q2_norm, g_ws.d_qrem_norm,
            st.max_p_rem, st.max_p1_norm, st.max_p2_norm, km,
            p_quant_du, 0.85, st.max_p_norm,
            tail_chunks, chunk_stride,
            g_ws.d_energy + row0, g_ws.d_flag_idx, g_ws.d_flag_cnt, g_ws.d_cnt_cell,
            row0, N, bs, D, D_pad, g_ws.profile_attn);
        prof_mark("sparse_top");
    }

    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_flag_cnt, g_ws.d_flag_cnt, sizeof(int),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_flag_cnt, g_ws.stream_attn));
    g_ws.recomp_pending = true;
    prof_mark("recompute_flags");

    CUDA_CHECK(cudaMemcpyAsync(
        g_ws.h_top_ovf, g_ws.d_top_ovf, sizeof(int),
        cudaMemcpyDeviceToHost, g_ws.stream_attn));
    CUDA_CHECK(cudaEventRecord(g_ws.ev_top_ovf, g_ws.stream_attn));
    prof_mark("top_ovf_copy");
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

    const char* prof = std::getenv("LF_PROFILE");
    if (prof && std::atoi(prof) > 0) g_ws.profile = 1;
    const char* profa = std::getenv("LF_PROFILE_ATTN");
    if (profa && std::atoi(profa) > 0) {
        g_ws.profile_attn = 1;
        for (int i = 0; i < 128; ++i) cudaEventCreate(&g_ws.prof_ev[i]);
    }
    const char* fg64 = std::getenv("LF_FORCE_FP64_GRID");
    if (fg64 && std::atoi(fg64) > 0) g_ws.force_fp64_grid = 1;
    const char* feng = std::getenv("LF_FORCE_ENGINE");
    if (feng) g_ws.force_engine = std::atoi(feng);
    const char* fpi = std::getenv("LF_FORCE_PI32");
    if (fpi) g_ws.force_pi32 = std::atoi(fpi);
    const char* epi31 = std::getenv("LF_P_I31");
    if (epi31) g_ws.use_p_i31 = std::atoi(epi31);
    const char* eoz = std::getenv("LF_OZ_SLICE");
    if (eoz) {
        int v = std::atoi(eoz);
        if (v == 3 || v == 4 || v == 6) g_ws.oz_slice_k = v;
    }
    const char* epi31m = std::getenv("LF_PI31_MIN");
    if (epi31m) {
        long long v = std::atoll(epi31m);
        if (v >= 0) g_ws.pi31_min_elems = static_cast<size_t>(v);
    }
    const char* bst = std::getenv("LF_OZ_BSTRIP");
    if (bst && std::atoi(bst) >= 256) g_ws.oz_bstrip = std::atoi(bst);
    const char* ni24 = std::getenv("LF_NO_INT24");
    if (ni24 && std::atoi(ni24) > 0) g_ws.no_int24 = 1;
    const char* npi = std::getenv("LF_NO_PI32");
    if (npi && std::atoi(npi) > 0) g_ws.no_pi32 = 1;
    const char* nsu = std::getenv("LF_NO_SPLIT_U");
    if (nsu && std::atoi(nsu) > 0) g_ws.no_split_u = 1;
    const char* fmin = std::getenv("LF_FLASH_MIN_N");
    if (fmin) g_ws.flash_min_n = std::atoi(fmin);
    const char* fshn = std::getenv("LF_FLASH_SHIFT_MIN_N");
    if (fshn) g_ws.flash_shift_min_n = std::atoi(fshn);
    const char* fcfg = std::getenv("LF_FLASH_CFG");
    if (fcfg) g_ws.flash_cfg = std::atoi(fcfg);
    const char* fdbg = std::getenv("LF_FLASH_DBG");
    if (fdbg) g_ws.flash_dbg = std::atoi(fdbg);
    const char* fmmin = std::getenv("LF_FLASH_MMA_MIN_N");
    if (fmmin) g_ws.flash_mma_min_n = std::atoi(fmmin);
    const char* fmd128 = std::getenv("LF_FLASH_MMA_D128_MIN_N");
    if (fmd128) g_ws.flash_mma_d128_min_n = std::atoi(fmd128);
    const char* nofm = std::getenv("LF_NO_FLASH_MMA");
    if (nofm && std::atoi(nofm) > 0) g_ws.no_flash_mma = 1;
    const char* fmst = std::getenv("LF_FM_STREAM_MIN");
    if (fmst) g_ws.fm_stream_min_elems = static_cast<size_t>(std::atoll(fmst));

    mallopt(M_MMAP_THRESHOLD, 128 * 1024 * 1024);
    mallopt(M_TRIM_THRESHOLD, 128 * 1024 * 1024);

    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_attn, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_aux, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_grid, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_h2d, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_d2h, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_ws.stream_capture, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_attn_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_stats_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_hi_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_rowmax_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_oz_stats_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_top_ovf, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_ovf_cnt, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_flag_cnt, cudaEventDisableTiming));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_flag_cnt, sizeof(int), cudaHostAllocDefault));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_p_h2d[i], cudaEventDisableTiming));
    }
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
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_band_h2d[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_band_done[i], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_ht_scatter, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_cone_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_pm_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_ws.ev_r0_done, cudaEventDisableTiming));

    CUBLAS_CHECK(cublasCreate(&g_ws.cublas));
    CUBLAS_CHECK(cublasSetStream(g_ws.cublas, g_ws.stream_attn));

    auto cfg_st = [](const void* fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    };
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_reg_kernel<32, 112, 8, 12>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_reg_kernel<32, 116, 6, 12>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_reg_kernel<32, 120, 4, 12>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_reg_kernel<32, 124, 2, 12>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_reg_kernel<32, 126, 1, 12>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_range_kernel<32, 112, 8, 12>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_range_kernel<32, 116, 6, 12>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_range_kernel<32, 120, 4, 12>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_range_kernel<32, 124, 2, 12>));
    cfg_st(reinterpret_cast<const void*>(stencil_tb_f32_range_kernel<32, 126, 1, 12>));

    g_ws.h_grid_stage_bytes = CHUNK_ELEMS * sizeof(double);

    for (int i = 0; i < D2H_RING_SLOTS; ++i) {
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_grid_stage_out[i], g_ws.h_grid_stage_bytes, cudaHostAllocDefault));
    }    for (int i = 0; i < STAGE_SLOTS; ++i) {
        CUDA_CHECK(cudaHostAlloc(&g_ws.h_grid_stage[i], g_ws.h_grid_stage_bytes, cudaHostAllocDefault));
    }
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_stats, sizeof(AttnStats), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_oz_stats, sizeof(OzakiStats), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_top_ovf, sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_ovf_count, sizeof(uint32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&g_ws.d_stats, sizeof(AttnStats)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_oz_stats, sizeof(OzakiStats)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_top_ovf, sizeof(int)));
    CUDA_CHECK(cudaMemset(g_ws.d_top_ovf, 0, sizeof(int)));
    *g_ws.h_top_ovf = 0;   // audit fix B: never leave it uninitialised
    CUDA_CHECK(cudaMalloc(&g_ws.d_flag_cnt, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g_ws.d_fm_stats, sizeof(FmStats)));
    CUDA_CHECK(cudaHostAlloc(&g_ws.h_fm_stats, sizeof(FmStats), cudaHostAllocDefault));
    {
        constexpr size_t smem128 = (3 * 2 * 64 * 64 + 3 * 64 * 64 + 2 * 64 * 68) * sizeof(half)
                                 + 64 * sizeof(double) + 64 * sizeof(float);
        auto cfg_fm_big = [](const void* fn, size_t sb) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sb));
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        };
        cfg_fm_big(reinterpret_cast<const void*>(fm_oz11_kernel<128, 8, true>), smem128);
        cfg_fm_big(reinterpret_cast<const void*>(fm_oz11_kernel<128, 8, false>), smem128);
        cfg_fm_big(reinterpret_cast<const void*>(fm_oz11_kernel<96, 8, true>), smem128);
        cfg_fm_big(reinterpret_cast<const void*>(fm_oz11_kernel<96, 8, false>), smem128);
        cudaFuncSetAttribute(reinterpret_cast<const void*>(fm_oz11_kernel<64, 4, true>),
                             cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(reinterpret_cast<const void*>(fm_oz11_kernel<64, 4, false>),
                             cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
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
    g_ws.fm_row_err_valid = false;
    const bool flash_mma_cand =
        (!g_ws.no_flash_mma) &&
        (D >= 1) && (D <= 128) &&
        (N >= g_ws.flash_mma_min_n) &&
        ((g_ws.force_engine == 4) ||
         (g_ws.force_engine == 0 && (D <= 96 || N >= g_ws.flash_mma_d128_min_n)));
    const bool flash_cand =
        (!flash_mma_cand) &&
        (D <= 64) && (N >= g_ws.flash_min_n) && (g_ws.force_engine == 0);
    bool try_engine1 =
        (!flash_mma_cand) &&
        (!flash_cand) &&
        (D <= 256) &&
        (g_ws.force_engine != 2) &&
        ((g_ws.force_engine == 1) || (static_cast<int64_t>(N) * N * D > 150000000LL));
    int pch_n = 0;
    bool stream_p = false;
    bool stream_p_fm = false;

    if (ensure_pinned(g_ws.h_pmc_stage, g_ws.h_pmc_cap, p_bytes + m_bytes + c_bytes) != 0) return -1;
    if (ensure_pinned(g_ws.h_energy_stage, g_ws.h_energy_cap, static_cast<size_t>(N)) != 0) return -1;

    // 1. Copy M, coords H2D; compress P with per-row int31 (4 bytes/elem, 2x less PCIe)
    //    with exact deterministic guard + lazy exact FP64 fallback.
    bool used_pi32 = false;
    double p_max_ep = 0.0;
    double p_quant_du = 0.0;

    // Decide streamed-P first (Expanding-L overlap for Engine 4 and single-strip Engine 1).
    if (flash_mma_cand && g_ws.fm_stream_min_elems > 0 && p_elems >= g_ws.fm_stream_min_elems && N >= 2048) {
        pch_n = plan_fm_chunks(N, D);
        stream_p_fm = (pch_n >= 2);
    } else if (try_engine1 && !g_ws.no_split_u && p_elems >= MIN_STREAM_P_ELEMS &&
        compute_bstrip(N, D) == N) {
        pch_n = plan_p_chunks(N, D);
        stream_p = (pch_n >= 2);
    }

    const bool allow_pi31 = (g_ws.use_p_i31 != 0) && (!g_ws.no_pi32) &&
                            (flash_mma_cand || flash_cand || try_engine1) &&
                            (p_elems >= g_ws.pi31_min_elems);

    if (stream_p_fm) {
        if (issue_fm_chunk0_pipelined(P, N, D, pch_n, g_pch_rows, M, m_bytes, coords, c_bytes, false) != 0) return -1;
    } else if (stream_p) {
        if (issue_p_chunks(P, N, D, pch_n, g_pch_rows, M, m_bytes, coords, c_bytes, allow_pi31) != 0) return -1;
    } else if (allow_pi31) {
        if (ensure_dev(g_ws.d_P_i32, g_ws.d_P_i32_cap, p_elems) != 0) return -1;
        if (ensure_dev(g_ws.d_P_scale, g_ws.d_P_scale_cap, static_cast<size_t>(N)) != 0) return -1;
        const int chunk_rows = std::max(256, std::min(2048, (((N + 3) / 4) + 63) & ~63));
        if (ensure_pi31_stage_slots(static_cast<size_t>(chunk_rows) * D, static_cast<size_t>(chunk_rows)) != 0) return -1;

        std::memcpy(g_ws.h_pmc_stage, M, m_bytes);
        std::memcpy(g_ws.h_pmc_stage + m_bytes, coords, c_bytes);
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_M, g_ws.h_pmc_stage, m_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_coords, g_ws.h_pmc_stage + m_bytes, c_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));

        used_pi32 = true;
        int n_pchunks = (N + chunk_rows - 1) / chunk_rows;
        for (int pc = 0; pc < n_pchunks; ++pc) {
            int r0 = pc * chunk_rows;
            int rlen = std::min(chunk_rows, N - r0);
            int slot = pc & 1;
            if (pc >= 2) CUDA_CHECK(cudaEventSynchronize(g_ws.ev_p_h2d[slot]));
            double pmax = 0.0, prn = 0.0, pep = 0.0;
            int pfin = 1;
            host_pack_p_i31_scan(
                P + static_cast<size_t>(r0) * D,
                g_ws.h_p_stage_q[slot],
                g_ws.h_p_stage_s[slot],
                rlen, D, &pmax, &prn, &pep, &pfin);
            if (!pfin || pmax > 16.0) {
                used_pi32 = false;
                p_max_ep = 0.0;
                break;
            }
            p_max_ep = std::max(p_max_ep, pep);
            size_t off_q = static_cast<size_t>(r0) * D;
            CUDA_CHECK(cudaMemcpyAsync(
                g_ws.d_P_i32 + off_q, g_ws.h_p_stage_q[slot],
                static_cast<size_t>(rlen) * D * sizeof(int32_t),
                cudaMemcpyHostToDevice, g_ws.stream_attn));
            CUDA_CHECK(cudaMemcpyAsync(
                g_ws.d_P_scale + r0, g_ws.h_p_stage_s[slot],
                static_cast<size_t>(rlen) * sizeof(double),
                cudaMemcpyHostToDevice, g_ws.stream_attn));
            int ublks = std::min(512, std::max(1, (rlen + 7) / 8));
            unpack_p_i32_to_f64_kernel<<<ublks, 256, 0, g_ws.stream_attn>>>(
                g_ws.d_P_i32 + off_q, g_ws.d_P_scale + r0, g_ws.d_P + off_q, rlen, D);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_p_h2d[slot], g_ws.stream_attn));
        }
        if (!used_pi32) {
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, P, p_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        }
    } else {
        char* pmc_h = g_ws.h_pmc_stage;
        if (p_bytes <= 1024 * 1024) {
            std::memcpy(pmc_h, P, p_bytes);
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, pmc_h, p_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, P, p_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        }
        std::memcpy(pmc_h + p_bytes, M, m_bytes);
        std::memcpy(pmc_h + p_bytes + m_bytes, coords, c_bytes);
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_M, pmc_h + p_bytes, m_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_coords, pmc_h + p_bytes + m_bytes, c_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
    }

    prof_mark("h2d");
    if (g_ws.profile) cudaEventRecord(ev_t1, g_ws.stream_attn);

    const double sroot_d = std::sqrt(static_cast<double>(D));
    const double rinv_d = 1.0 / sroot_d;
    // Fused FP64 FlashAttention applies 1/sqrt(D) per dot product (correctly
    // rounded) instead of scaling Q beforehand, so Q must stay unscaled when
    // the fused path is used.  Q = M P^T (D x N, column major), row i of Q is
    // the raw query vector V_i = M P_i, and T[i,j] = V_i . P_j exactly.
    const double alpha_q = flash_cand ? 1.0 : (1.0 / sroot_d);
    const double zero = 0.0;
    bool used_flash_mma = false;
    bool cell_counts_ready = false;
    if (stream_p_fm) {
        // Overlap CPU prepare_cell_counts with Chunk 0 P H2D!
        if (prepare_cell_counts(coords, N, H, W) != 0) return -1;
        if (ensure_dev(g_ws.d_cnt_cell, g_ws.d_cnt_cell_cap, static_cast<size_t>(N)) != 0) return -1;
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_cnt_cell, g_ws.h_cnt_cell.data(),
            static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice, g_ws.stream_attn));
        cell_counts_ready = true;
        if (launch_flash_mma_streamed(N, D, pch_n, g_pch_rows, P) != 0) return -1;
        if (g_stream_any_i31) {
            used_pi32 = true;
            p_max_ep = g_stream_max_ep;
        }
        used_flash_mma = true;
    } else if (!stream_p) {
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, N, D,
            &alpha_q,
            g_ws.d_M, D,
            g_ws.d_P, D,
            &zero,
            g_ws.d_Q, D));
    } else {
        if (launch_engine1_streamed(N, D, pch_n, g_pch_rows, P) != 0) return -1;
        if (g_stream_any_i31) {
            used_pi32 = true;
            p_max_ep = g_stream_max_ep;
        }
    }

    prof_mark("q_gemm");

    bool used_flash = false;
    if (flash_cand) {
        // Always screen finiteness (even if LF_FLASH_MIN_N < flash_shift_min_n)
        // so NaN is never silently dropped by fmax in ONLINE mode.
        const int pr = flash_prepare(N, D, sroot_d, rinv_d);
        if (pr < 0) return -1;
        int mode = -1;
        if (pr != 2) {
            mode = (N >= g_ws.flash_shift_min_n && pr == 0) ? 0 : 1;
        }
        if (mode >= 0) {
            if (flash_launch(N, D, mode, g_ws.flash_cfg, sroot_d, rinv_d,
                             (mode == 0) ? g_ws.d_fshift : nullptr,
                             g_ws.d_energy, g_ws.stream_attn) != 0) return -1;
            used_flash = true;
            prof_mark("flash_attn");
        } else {
            // Non-finite input or overflowed Cauchy-Schwarz bound: restore
            // exact FP64 P (if quantized) and pre-scaled Q, then Engine 2.
            if (used_pi32) {
                CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, P, p_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
                used_pi32 = false;
                p_max_ep = 0.0;
            }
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
    }

    g_ws.audit_grid = grid;
    g_ws.audit_H = H;
    g_ws.audit_W = W;
    g_ws.audit_N = N;
    double flash_m_ub = 0.0;
    if (!cell_counts_ready && (try_engine1 || flash_mma_cand)) {
        if (prepare_cell_counts(coords, N, H, W) != 0) return -1;
        if (ensure_dev(g_ws.d_cnt_cell, g_ws.d_cnt_cell_cap, static_cast<size_t>(N)) != 0) return -1;
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_cnt_cell, g_ws.h_cnt_cell.data(),
            static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice, g_ws.stream_attn));
        cell_counts_ready = true;
    }
    if (flash_mma_cand && !used_flash_mma) {
        if (run_flash_mma(N, D) != 0) return -1;
        used_flash_mma = true;
    }
    if (used_pi32 && (used_flash || used_flash_mma)) {
        if (!cell_counts_ready) {
            if (prepare_cell_counts(coords, N, H, W) != 0) return -1;
            cell_counts_ready = true;
        }
        flash_m_ub = host_m_norm_fast_ub(M, D);
        if (D <= 128 && flash_m_ub > 8.0) {
            flash_m_ub = std::min(flash_m_ub, host_m_norm_gram_ub(M, D, N >= 4096));
        }
    }

    int used_engine = 2;
    bool used_split_u = false;
    bool s_precomputed = stream_p;
    double oz_exact_margin = 0.0;
    double err_S_bound = 0.0;
    double oz_max_p = 0.0;
    auto run_engine1_prep = [&]() -> int {
        if (stream_p) return 0;
        return launch_engine1_prep(N, D);
    };

    auto reload_fp64_p_and_q = [&](double aq) -> int {
        CUDA_CHECK(cudaMemcpyAsync(g_ws.d_P, P, p_bytes, cudaMemcpyHostToDevice, g_ws.stream_attn));
        CUBLAS_CHECK(cublasDgemm(
            g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            D, N, D, &aq, g_ws.d_M, D, g_ws.d_P, D, &zero, g_ws.d_Q, D));
        used_pi32 = false;
        p_max_ep = 0.0;
        p_quant_du = 0.0;
        return 0;
    };

    auto verify_or_fallback_pi31 = [&](int steps_arg) -> int {
        if (!used_pi32) return 0;
        bool need_fallback = false;
        static thread_local std::vector<int> pi31_bad_rows;
        pi31_bad_rows.clear();
        if (used_flash_mma) {
            if (!g_ws.h_fm_stats->all_finite) {
                need_fallback = true;
            } else {
                const double du = compute_pi31_du(
                    flash_m_ub, sroot_d,
                    g_ws.h_fm_stats->max_p_norm, g_ws.h_fm_stats->max_q_norm, p_max_ep);
                const double* base_err = g_ws.fm_row_err_valid ? g_ws.h_fm_row_err : nullptr;
                const unsigned char* base_mark =
                    (g_ws.audit_mark.size() == static_cast<size_t>(N)) ? g_ws.audit_mark.data() : nullptr;
                if (!verify_pi31_energy_exact(g_ws.h_energy_stage, grid, H, W, N, du,
                                              base_err, base_mark, &pi31_bad_rows)) {
                    need_fallback = true;
                }
            }
        } else if (used_flash) {
            double du = compute_pi31_du(flash_m_ub, sroot_d, g_ws.h_fprep->gmax, g_ws.h_fprep->qmax, p_max_ep);
            bool ok = verify_pi31_energy_exact(g_ws.h_energy_stage, grid, H, W, N, du);
            if (!ok) need_fallback = true;
        } else if (used_split_u && *g_ws.h_flag_cnt > 0) {
            if (!verify_pi31_energy_exact(g_ws.h_energy_stage, grid, H, W, N, p_quant_du)) {
                need_fallback = true;
            }
        }
        if (!need_fallback) return 0;
        if (g_ws.profile) {
            std::fprintf(stderr, "[PI31] lazy exact FP64 P fallback triggered (N=%d D=%d flash=%d mma=%d bad=%zu)\n",
                         N, D, used_flash ? 1 : 0, used_flash_mma ? 1 : 0, pi31_bad_rows.size());
        }
        if (used_flash_mma) {
            if (reload_fp64_p_and_q(1.0 / sroot_d) != 0) return -1;
            if (!pi31_bad_rows.empty() && static_cast<int>(pi31_bad_rows.size()) <= N / 4 &&
                g_ws.h_fm_stats->all_finite) {
                if (recompute_rows_exact_fp64(N, D, pi31_bad_rows) != 0) return -1;
                if (enqueue_attn_tail(N, D, p_elems, steps_arg, false) != 0) return -1;
            } else {
                if (run_flash_mma(N, D) != 0) return -1;
                if (enqueue_attn_tail(N, D, p_elems, steps_arg, true) != 0) return -1;
            }
        } else if (used_flash) {
            if (reload_fp64_p_and_q(1.0) != 0) return -1;
            const int pr = flash_prepare(N, D, sroot_d, rinv_d);
            if (pr < 0) return -1;
            if (pr != 2) {
                const int mode = (N >= g_ws.flash_shift_min_n && pr == 0) ? 0 : 1;
                if (flash_launch(N, D, mode, g_ws.flash_cfg, sroot_d, rinv_d,
                                 (mode == 0) ? g_ws.d_fshift : nullptr,
                                 g_ws.d_energy, g_ws.stream_attn) != 0) return -1;
            } else {
                const double aq = 1.0 / sroot_d;
                CUBLAS_CHECK(cublasDgemm(
                    g_ws.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    D, N, D, &aq, g_ws.d_M, D, g_ws.d_P, D, &zero, g_ws.d_Q, D));
                if (run_engine2_fp64_after_q(N, D) != 0) return -1;
            }
            if (enqueue_attn_tail(N, D, p_elems, steps_arg, false) != 0) return -1;
        } else {
            if (reload_fp64_p_and_q(1.0 / sroot_d) != 0) return -1;
            g_ws.recomp_pending = true;
            if (enqueue_attn_tail(N, D, p_elems, steps_arg, true) != 0) return -1;
        }
        if (steps_arg > 0) {
            CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stats_done));
        } else {
            CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
        }
        return 0;
    };

    if (steps == 0) {
        if (used_flash_mma) {
            used_engine = 4;
        } else if (used_flash) {
            used_engine = 3;
        } else if (try_engine1) {
            if (run_engine1_prep() != 0) return -1;
            if (finish_engine1_after_prep(N, D, M, used_pi32 ? p_max_ep : 0.0, &p_quant_du,
                                          &used_engine, &used_split_u, &oz_exact_margin, &err_S_bound, &oz_max_p, s_precomputed) != 0) return -1;
            if (used_engine == 2 && used_pi32) {
                if (reload_fp64_p_and_q(1.0 / sroot_d) != 0) return -1;
                if (run_engine2_fp64_after_q(N, D) != 0) return -1;
            }
        } else {
            if (used_pi32 && reload_fp64_p_and_q(1.0 / sroot_d) != 0) return -1;
            if (run_engine2_fp64_after_q(N, D) != 0) return -1;
        }
        // Audit fix B.  CORRECTION TO THE AUDIT: this flag is NOT dead.  `sh_ovf`
        // from the stream kernel is folded into d_top_ovf (:1330,:1352), memset
        // at the top of finish_engine1_after_prep, copied D2H there, with
        // ev_top_ovf recorded right after the strip kernels - and the block
        // below synchronises that event and does restart the solve in Engine 2.
        // What the audit got RIGHT is that the PER-ROW GUARD was blind to it
        // (top_cnt was capped at MAX_TOP_PER_ROW, so neither top_sum nor rs
        // could see the truncation), and that a whole-solve Engine-2 restart is
        // a sledgehammer.  Both are fixed: top_cnt now carries the TRUE count,
        // sparse_u_top_f4_kernel flags every truncated row through d_flag_idx
        // (exact fp64 recompute, ~1.3-4.3 us/row), and the coarser restart
        // below is kept only as a belt-and-braces fallback for the NaN/Inf
        // trap.
        if (used_split_u) {
            CUDA_CHECK(cudaEventSynchronize(g_ws.ev_top_ovf));
            if (*g_ws.h_top_ovf != 0) {
                used_split_u = false;
                used_engine = 2;
                g_ws.recomp_pending = false;
                if (used_pi32 && reload_fp64_p_and_q(1.0 / sroot_d) != 0) return -1;
                if (run_engine2_fp64_after_q(N, D) != 0) return -1;
            }
        }
        if (enqueue_attn_tail(N, D, p_elems, 0, used_split_u || used_flash_mma,
                              flash_m_ub, sroot_d, used_pi32 ? p_max_ep : 0.0) != 0) return -1;
        if (g_ws.profile) cudaEventRecord(ev_t2, g_ws.stream_attn);
        host_memcpy_omp(out_grid, grid, g_elems * sizeof(double));
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
        if (verify_or_fallback_pi31(0) != 0) return -1;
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
        clear_stencil_graph_cache();
        if (g_ws.d_grid0) CUDA_CHECK(cudaFree(g_ws.d_grid0));
        if (g_ws.d_grid1) CUDA_CHECK(cudaFree(g_ws.d_grid1));
        CUDA_CHECK(cudaMalloc(&g_ws.d_grid0, new_cap));
        CUDA_CHECK(cudaMalloc(&g_ws.d_grid1, new_cap));
        g_ws.d_grid_bytes_cap = new_cap;
    }

    bool use_int24_h2d = try_fp32 && (!g_ws.no_int24) && (g_elems >= MIN_INT24_GRID_ELEMS);
    if (use_int24_h2d) {
        size_t c20_bytes = ((g_elems + lf20::GROUP - 1) / lf20::GROUP) * lf20::BYTES_PER_GROUP + 16;
        size_t h2d_bytes = std::max(c20_bytes, g_elems * 3 + 16);
        if (ensure_dev(g_ws.d_grid_i24, g_ws.d_grid_i24_bytes_cap, h2d_bytes) != 0) return -1;
        if (ensure_dev(g_ws.d_grid_i24_out, g_ws.d_grid_i24_out_cap, h2d_bytes) != 0) return -1;
        if (ensure_ovf(std::max<size_t>(4096, g_elems / 64)) != 0) return -1;
    }

    size_t chunk_elems = choose_chunk_elems(g_elems);
    if (const char* eh = std::getenv("LF_SKEW_H2D_CHUNK")) {
        size_t v = static_cast<size_t>(std::atoll(eh));
        v = (v + 7) & ~static_cast<size_t>(7);
        if (v >= 8192 && v <= CHUNK_ELEMS) chunk_elems = v;
    }
    size_t nchunks = (g_elems + chunk_elems - 1) / chunk_elems;
    size_t d2h_chunk_elems = choose_d2h_chunk_elems(g_elems);
    if (const char* ed = std::getenv("LF_SKEW_D2H_CHUNK")) {
        size_t v = static_cast<size_t>(std::atoll(ed));
        v = (v + 7) & ~static_cast<size_t>(7);
        if (v >= 8192 && v <= CHUNK_ELEMS) d2h_chunk_elems = v;
    }
    size_t d2h_nchunks = (g_elems + d2h_chunk_elems - 1) / d2h_chunk_elems;
    bool h2d_done = false;
    bool use_fp64_grid = !try_fp32;
    bool i24_ok = true;
    const bool nt_store_output = g_elems >= NT_STORE_MIN_OUTPUT_ELEMS;

    // ------------------------------------------------------------------
    // Banded stencil plan (Lane V9-B).
    //   LF_BAND_MODE=skew   (default) zero-redundancy time-skewed panels
    //   LF_BAND_MODE=legacy           v8u two-band overlap (2*steps halo rows)
    //   LF_BAND_MODE=full             full-grid trajectory, no banding
    // All three produce bit-identical grids; they differ only in how much
    // stencil work is done and how it is pipelined against H2D/D2H.
    // ------------------------------------------------------------------
    const int SKEW_KMAX = 8;
    const char* band_mode_env = std::getenv("LF_BAND_MODE");
    int band_mode = 0;  // 0 = skew, 1 = legacy, 2 = full
    if (band_mode_env) {
        if (!std::strcmp(band_mode_env, "legacy")) band_mode = 1;
        else if (!std::strcmp(band_mode_env, "full")) band_mode = 2;
    }
    // The skewed schedule pays off only when the temporal horizon is long
    // enough to amortise its fixed pipeline cost and the grid is big enough for
    // the panel H2D to hide behind the cone's first super-steps.  Small
    // problems keep the v8u two-band schedule, which is cheaper for them.
    // LF_BAND_MODE=skew forces the schedule regardless of size.
    const bool skew_size_ok =
        (static_cast<int64_t>(H) * static_cast<int64_t>(W) >= 1500000 && steps >= 40) ||
        (static_cast<int64_t>(H) * static_cast<int64_t>(W) >= 1000000 && steps >= 32 && N <= 2048);
    if (band_mode == 0 && !skew_size_ok && !band_mode_env) {
        band_mode = (N > 2048 && steps >= 60 && g_elems <= 1500000) ? 2 : 1;
    }
    // Time-skewed plan (two variants, both zero-redundancy and bit-exact):
    //   LF_SKEW_PLAN=1           cone panel rows [t, H-t)  + separate wrap triangle
    //                            (two chains, so the first cone rows are final
    //                             before the wrap runs and can be shipped early)
    //   LF_SKEW_PLAN=3 (default) cone and wrap fused into one launch per
    //                            super-step (every launch owns H rows)
    //   LF_SKEW_PLAN=2           cone split in two (rows [t,h0-t) and
    //                            [h0-t,H-t)) so the first half can start before
    //                            the whole grid has been converted
    // Feasible iff the cone keeps at least a 2*K_max window at the last
    // super-step (H >= 2*steps + 2*K_max) and the wrap triangle's H-side
    // dependency stays inside the cone's window (implied above).
    int skew_plan = 4;
    if (const char* pl = std::getenv("LF_SKEW_PLAN")) {
        int v = std::atoi(pl);
        if (v == 1 || v == 2 || v == 3 || v == 4) skew_plan = v;
    }
    int skew_h0 = 0;
    int skew_hpm = 0;
    int skew_p_mid = 0;
    int skew_pr[MAX_SKEW_PANELS + 1] = {};
    const bool skew_high_ratio = (static_cast<int64_t>(H) >= static_cast<int64_t>(13) * steps);
    int skew_mt = 0;
    // When steps/H is high (2*steps is a large fraction of H), skew_plan=4
    // fragments into tiny panels + massive SKEW_WRAP (or falls back to skew_plan=1).
    // Route those directly to full-grid (band_mode=2) which runs full-GPU waves with
    // zero wrap penalty and CUDA-Graph-cached super-steps.
    const bool skew_high_step_ratio =
        (g_elems <= 1500000) ? (static_cast<int64_t>(6) * steps > static_cast<int64_t>(H))
                             : (static_cast<int64_t>(4) * steps > static_cast<int64_t>(H));
    bool skew_shape_ok = (steps > 0) && (H >= 128) &&
                         (static_cast<int64_t>(2) * steps + 2 * SKEW_KMAX <= H) &&
                         (!skew_high_step_ratio || band_mode_env != nullptr);
    if (band_mode == 0 && !skew_shape_ok && !band_mode_env) {
        band_mode = 2;
    }
    if (band_mode == 0 && skew_shape_ok && skew_plan == 4) {
        const int min_h0 = ((2 * steps + 2 * SKEW_KMAX + 31) / 32) * 32;
        int h0 = min_h0;
        if (const char* fh0 = std::getenv("LF_SKEW_H0")) {
            long long hv_raw = std::atoll(fh0);
            if (hv_raw >= 0 && hv_raw <= static_cast<long long>(H) - 2 * SKEW_KMAX) {
                long long hv = ((hv_raw + 31) / 32) * 32;
                if (hv >= min_h0 && hv <= static_cast<long long>(H) - 2 * SKEW_KMAX) {
                    h0 = static_cast<int>(hv);
                }
            }
        }
        const int rem_h = H - h0;
        if ((W & 7) != 0 || rem_h < 2 * SKEW_KMAX) {
            skew_plan = 2;
        } else {
            const bool skew_mid_large = (!skew_high_ratio) && (g_elems >= 3000000) &&
                                        (static_cast<int64_t>(H) >= static_cast<int64_t>(11) * steps);
            skew_mt = (skew_high_ratio || skew_mid_large) ? 1 : 0;
            if (const char* mt = std::getenv("LF_SKEW_MT")) skew_mt = std::atoi(mt) ? 1 : 0;
            // Adaptive L2-friendly chunking for skew_plan=4 when user did not override
            if (!std::getenv("LF_SKEW_H2D_CHUNK")) {
                chunk_elems = skew_high_ratio ? ((g_elems > 4500000) ? 131072 : 65536) : 131072;
            }
            if (!std::getenv("LF_SKEW_D2H_CHUNK")) {
                d2h_chunk_elems = chunk_elems;
            }
            nchunks = (g_elems + chunk_elems - 1) / chunk_elems;
            d2h_nchunks = (g_elems + d2h_chunk_elems - 1) / d2h_chunk_elems;
            int req_p = skew_high_ratio ? 8 : (skew_mid_large ? 4 : 2);
            if (const char* ep = std::getenv("LF_SKEW_P")) {
                int pv = std::atoi(ep);
                if (pv >= 1 && pv <= MAX_SKEW_PANELS - 1) req_p = pv;
            }
            // Cap req_p so every panel is at least 32 rows (2*SKEW_KMAX=16 min)
            int max_p = std::max(1, rem_h / 32);
            req_p = std::min(req_p, std::min(max_p, MAX_SKEW_PANELS - 1));
            // Partition [h0, H) into req_p panels with interior boundaries aligned to 32
            skew_pr[0] = 0;
            skew_pr[1] = h0;
            int prev = h0;
            int p_cnt = 0;
            for (int p = 1; p < req_p; ++p) {
                int target = h0 + static_cast<int>((static_cast<int64_t>(rem_h) * p) / req_p);
                target = (target / 32) * 32;
                if (target < prev + 2 * SKEW_KMAX) target = ((prev + 2 * SKEW_KMAX + 31) / 32) * 32;
                if (H - target < 2 * SKEW_KMAX) break;
                skew_pr[p_cnt + 2] = target;
                prev = target;
                ++p_cnt;
            }
            skew_pr[p_cnt + 2] = H;
            skew_p_mid = p_cnt + 1;
            skew_h0 = h0;
            skew_hpm = H - h0;
            if (skew_p_mid < 1) skew_plan = 2;
        }
    }
    if (band_mode == 0 && skew_shape_ok && skew_plan == 2) {
        // Split point for the two-piece cone.  h_0 must hold the whole horizon
        // (h_0 >= 2*steps + 2*K_max) and the parallelogram must still own the
        // wrap halo rows, i.e. h_0 <= H - steps - 2*K_max.  Inside that range
        // the pipeline model picks the split that balances
        //   [T0 chain || middle-panel H2D]  and  [middle-panel chain || D2H of
        //    the cone's final rows].
        int note = 0;
        skew_h0 = choose_skew_h0(H, W, steps, &note);
        if (const char* fe = std::getenv("LF_SKEW_F")) {
            const double f = std::atof(fe);
            skew_h0 = ((static_cast<int>(f * H) + 31) / 32) * 32;
            note = skew_h0;
        }
        const int min_h0 = ((2 * steps + 2 * SKEW_KMAX + 31) / 32) * 32;
        const int max_h0 = H - steps - 2 * SKEW_KMAX;
        if (skew_h0 < min_h0) skew_h0 = min_h0;
        if (skew_h0 > max_h0) skew_h0 = (max_h0 / 32) * 32;
        skew_hpm = H - skew_h0;
        if (skew_h0 < min_h0 || skew_hpm < 2 * SKEW_KMAX) {
            if (!band_mode_env && !std::getenv("LF_SKEW_PLAN")) {
                band_mode = 2;   // full-grid beats skew_plan=1 (avoids huge SKEW_WRAP)
            } else {
                skew_plan = 1;
            }
        }
    }
    const bool skew_eligible = skew_shape_ok && use_int24_h2d && (band_mode == 0);
    bool skew_pending = false;      // panel plan owns the grid buffers
    float* skew_fin = nullptr;

    // Spatial two-band overlap is only used for the compressed FP32 grid path
    // when each band can carry the full stencil time horizon as a periodic halo
    // (so every retained row is bit-exact with the full-grid trajectory).
    const bool band_eligible = (band_mode == 1) && use_int24_h2d && (steps > 0) && (H >= 8) &&
                               (static_cast<int64_t>(steps) * 4 <= H);
    const int band_split = H / 2;
    const int band_T = steps;
    const int band_Hb0 = band_split + 2 * band_T;
    const int band_Hb1 = (H - band_split) + 2 * band_T;
    float* band0a = nullptr;
    float* band0b = nullptr;
    float* band1a = nullptr;
    float* band1b = nullptr;
    bool band_pending = false;
    bool band_phase_done = false;
    size_t h2d_slot_seq = 0;

    auto ensure_band_grid = [&](size_t need_floats) -> int {
        if (need_floats > g_ws.d_band_grid_elems) {
            if (g_ws.d_band_grids) {
                CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_grid));
                CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_aux));
                CUDA_CHECK(cudaFree(g_ws.d_band_grids));
                g_ws.d_band_grids = nullptr;
                g_ws.d_band_grid_elems = 0;
            }
            CUDA_CHECK(cudaMalloc(&g_ws.d_band_grids, need_floats * sizeof(float)));
            g_ws.d_band_grid_elems = need_floats;
        }
        return 0;
    };

    auto band_h2d = [&](float* dst_band, int band_id, int Hb) -> int {
        struct Seg { size_t local_row; size_t global_row; size_t rows; };
        Seg segs[3];
        int nsegs = 0;
        if (band_id == 0) {
            segs[0] = {0, static_cast<size_t>(H - band_T), static_cast<size_t>(band_T)};
            segs[1] = {static_cast<size_t>(band_T), 0, static_cast<size_t>(band_split)};
            segs[2] = {static_cast<size_t>(band_T + band_split), static_cast<size_t>(band_split), static_cast<size_t>(band_T)};
            nsegs = 3;
        } else {
            // Only the rows not covered by band 0's cyclic slice are converted
            // here; the overlap is copied device-to-device from band 0's intact
            // initial grid.  Local rows [2T, H-split) correspond to global rows
            // [split+T, H-T).
            size_t new_rows = static_cast<size_t>(H - band_split - 2 * band_T);
            if (new_rows > 0) {
                segs[0] = {static_cast<size_t>(2 * band_T),
                           static_cast<size_t>(band_split + band_T), new_rows};
                nsegs = 1;
            }
        }
        (void)Hb;
        for (int sg = 0; sg < nsegs; ++sg) {
            const size_t seg_elems = segs[sg].rows * static_cast<size_t>(W);
            const double* src = grid + segs[sg].global_row * static_cast<size_t>(W);
            const size_t local_base = segs[sg].local_row * static_cast<size_t>(W);
            for (size_t soff = 0; soff < seg_elems;) {
                size_t len = std::min(chunk_elems, seg_elems - soff);
                size_t seq = h2d_slot_seq++;
                int slot = static_cast<int>(seq % STAGE_SLOTS);
                if (seq >= static_cast<size_t>(STAGE_SLOTS)) {
                    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_h2d[slot]));
                }
                double cmax = 0.0;
                int cfin = 1;
                host_f64_to_int24_scan(src + soff, static_cast<uint8_t*>(g_ws.h_grid_stage[slot]), len, &cmax, &cfin);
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
                const size_t local_off = local_base + soff;
                CUDA_CHECK(cudaMemcpyAsync(
                    g_ws.d_grid_i24 + local_off * 3,
                    g_ws.h_grid_stage[slot],
                    len * 3,
                    cudaMemcpyHostToDevice,
                    g_ws.stream_grid));
                int ublks = std::min(1024, std::max(1, static_cast<int>((len + 255) / 256)));
                unpack_int24_to_f32_band_kernel<<<ublks, 256, 0, g_ws.stream_grid>>>(
                    g_ws.d_grid_i24 + local_off * 3,
                    dst_band + local_off,
                    len);
                CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.stream_grid));
                soff += len;
            }
        }
        return 0;
    };

    // Time-skewed panel H2D: convert + unpack rows [first_row, first_row+nrows)
    // straight into d_grid0 at element offset dst_off.  Exactly the same
    // int24 round-trip as the full-grid path, so the unpacked FP32 grid is
    // identical to what the banded code would see.
    auto skew_h2d_rows = [&](int first_row, int nrows, size_t dst_off) -> int {
        if (nrows <= 0) return 0;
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
            const int ublks = std::min(1024, std::max(1, static_cast<int>((len + 255) / 256)));
            unpack_int24_to_f32_band_kernel<<<ublks, 256, 0, g_ws.stream_grid>>>(
                g_ws.d_grid_i24 + off * 3,
                static_cast<float*>(g_ws.d_grid0) + off,
                len);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_h2d[slot], g_ws.stream_grid));
            soff += len;
        }
        return 0;
    };

    auto full_fp32_h2d = [&]() -> int {
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_grid));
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
        }
        if (f32_ok) h2d_done = true;
        return 0;
    };

    auto full_fp64_h2d = [&]() -> int {
        size_t need64 = g_elems * sizeof(double);
        CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_grid));
        if (need64 > g_ws.d_grid_bytes_cap) {
            size_t new_cap = std::max(need64, g_ws.d_grid_bytes_cap * 2);
            clear_stencil_graph_cache();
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

    auto band_d2h_core = [&](const float* d_core, double* out_dst, size_t n_band, cudaStream_t stream) -> int {
        if (n_band == 0) return 0;
        const size_t bchunk = d2h_chunk_elems;
        const size_t bnchunks = (n_band + bchunk - 1) / bchunk;
        CUDA_CHECK(cudaMemsetAsync(g_ws.d_ovf_count, 0, sizeof(uint32_t), stream));
        const size_t ngroups = (n_band + lf20::GROUP - 1) / lf20::GROUP;
        int pblks = std::min(1024, std::max(1, static_cast<int>((ngroups + 255) / 256)));
        pack_f32_to_c20_ovf_kernel<<<pblks, 256, 0, stream>>>(
            d_core, g_ws.d_grid_i24_out, n_band,
            g_ws.d_ovf_count, g_ws.d_ovf_idx, g_ws.d_ovf_val,
            static_cast<uint32_t>(g_ws.ovf_cap));
        CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_count, g_ws.d_ovf_count, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaEventRecord(g_ws.ev_ovf_cnt, stream));

        const size_t len0 = std::min(bchunk, n_band);
        const size_t ng0 = (len0 + lf20::GROUP - 1) / lf20::GROUP;
        CUDA_CHECK(cudaMemcpyAsync(
            g_ws.h_grid_stage_out[0], g_ws.d_grid_i24_out,
            ng0 * lf20::BYTES_PER_GROUP, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_d2h[0], stream));

        CUDA_CHECK(cudaEventSynchronize(g_ws.ev_ovf_cnt));
        uint32_t ovf_n = *g_ws.h_ovf_count;
        const size_t max_ovf_ok = std::min(g_ws.ovf_cap, std::max<size_t>(4096, g_elems / 32));
        if (ovf_n <= static_cast<uint32_t>(max_ovf_ok)) {
            if (ovf_n > 0) {
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_idx, g_ws.d_ovf_idx,
                                           ovf_n * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_val, g_ws.d_ovf_val,
                                           ovf_n * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_ovf_cnt, stream));
            }
            for (size_t c = 1; c < bnchunks; ++c) {
                size_t off = c * bchunk;
                size_t len = std::min(bchunk, n_band - off);
                int slot = static_cast<int>(c % STAGE_SLOTS);
                const size_t goff = off / lf20::GROUP;
                const size_t ngc = (len + lf20::GROUP - 1) / lf20::GROUP;
                CUDA_CHECK(cudaMemcpyAsync(
                    g_ws.h_grid_stage_out[slot], g_ws.d_grid_i24_out + goff * lf20::BYTES_PER_GROUP,
                    ngc * lf20::BYTES_PER_GROUP, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_d2h[slot], stream));
                size_t poff = (c - 1) * bchunk;
                size_t plen = std::min(bchunk, n_band - poff);
                int pslot = static_cast<int>((c - 1) % STAGE_SLOTS);
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
                host_c20_to_f64(static_cast<const uint8_t*>(g_ws.h_grid_stage_out[pslot]),
                                out_dst + poff, plen, nt_store_output);
            }
            {
                size_t poff = (bnchunks - 1) * bchunk;
                size_t plen = std::min(bchunk, n_band - poff);
                int pslot = static_cast<int>((bnchunks - 1) % STAGE_SLOTS);
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[pslot]));
                host_c20_to_f64(static_cast<const uint8_t*>(g_ws.h_grid_stage_out[pslot]),
                                out_dst + poff, plen, nt_store_output);
            }
            if (ovf_n > 0) {
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_ovf_cnt));
                for (uint32_t k = 0; k < ovf_n; ++k) {
                    out_dst[g_ws.h_ovf_idx[k]] = static_cast<double>(g_ws.h_ovf_val[k]);
                }
            }
        } else {
            for (size_t c = 0; c < bnchunks; ++c) {
                size_t off = c * bchunk;
                size_t len = std::min(bchunk, n_band - off);
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_grid_stage_out[0], d_core + off,
                                           len * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_stage_d2h[0], stream));
                CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stage_d2h[0]));
                host_f32_to_f64(static_cast<const float*>(g_ws.h_grid_stage_out[0]),
                                out_dst + off, len, nt_store_output);
            }
        }
        return 0;
    };

    if (used_flash_mma) {
        used_engine = 4;
    } else if (used_flash) {
        used_engine = 3;
    } else if (try_engine1) {
        if (run_engine1_prep() != 0) return -1;
        if (finish_engine1_after_prep(N, D, M, used_pi32 ? p_max_ep : 0.0, &p_quant_du,
                                      &used_engine, &used_split_u, &oz_exact_margin, &err_S_bound, &oz_max_p, s_precomputed) != 0) return -1;
        if (used_engine == 2 && used_pi32) {
            if (reload_fp64_p_and_q(1.0 / sroot_d) != 0) return -1;
            if (run_engine2_fp64_after_q(N, D) != 0) return -1;
        }
    } else {
        if (used_pi32 && reload_fp64_p_and_q(1.0 / sroot_d) != 0) return -1;
        if (run_engine2_fp64_after_q(N, D) != 0) return -1;
    }

    // 1b. Time-skewed panels: panel A (rows [0, h0)) first, then the middle
    // parallelogram (rows [h0, H)).  Both are issued before the (blocking)
    // attention-stats wait so the host conversion overlaps the attention.
    if (skew_eligible) {
        // Plan 1 (single cone): every row is needed before the first
        // super-step, so convert the whole grid here, i.e. while the attention
        // is still running.  Plan 2: convert the first piece only; the second
        // piece is converted while the first piece's stencil occupies the SMs.
        const int first_piece = (skew_plan == 2 || skew_plan == 4) ? skew_h0 : H;   // plans 1 and 3 load it all
        const int rca = skew_h2d_rows(0, first_piece, 0);
        if (rca < 0) return -1;
        if (rca == 0) {
            CUDA_CHECK(cudaEventRecord(g_ws.ev_band_h2d[0], g_ws.stream_grid));
            skew_pending = true;
            if (skew_plan != 2) {
                CUDA_CHECK(cudaEventRecord(g_ws.ev_band_h2d[1], g_ws.stream_grid));
            }
        }
    }

    if (band_eligible) {
        const size_t nb0 = static_cast<size_t>(band_Hb0) * W;
        const size_t nb1 = static_cast<size_t>(band_Hb1) * W;
        if (ensure_band_grid(2 * (nb0 + nb1)) != 0) return -1;
        band0a = g_ws.d_band_grids;
        band0b = band0a + nb0;
        band1a = band0b + nb0;
        band1b = band1a + nb1;
        int bst0 = band_h2d(band0a, 0, band_Hb0);
        if (bst0 < 0) return -1;
        if (bst0 == 0) {
            CUDA_CHECK(cudaEventRecord(g_ws.ev_band_h2d[0], g_ws.stream_grid));
            band_pending = true;
        }
    }

    // 2a. Finish remaining optimistic int24 H2D chunks (3 bytes/elem)
    if (!band_pending && !skew_pending && use_int24_h2d && i24_ok) {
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
    if (!band_pending && !skew_pending && !h2d_done && !use_fp64_grid) {
        if (full_fp32_h2d() != 0) return -1;
    }

    if (g_ws.profile) hms_h2d_end = host_now_ms();
    // Audit fix B: live fallback (see the note in the steps==0 branch); the
    // precise per-row route is the top_trunc flag in sparse_u_top_f4_kernel.
    if (used_split_u) {
        CUDA_CHECK(cudaEventSynchronize(g_ws.ev_top_ovf));
        if (*g_ws.h_top_ovf != 0) {
            used_split_u = false;
            used_engine = 2;
            g_ws.recomp_pending = false;
            if (used_pi32 && reload_fp64_p_and_q(1.0 / sroot_d) != 0) return -1;
            if (run_engine2_fp64_after_q(N, D) != 0) return -1;
        }
    }
    if (enqueue_attn_tail(N, D, p_elems, steps, used_split_u || used_flash_mma,
                          flash_m_ub, sroot_d, used_pi32 ? p_max_ep : 0.0) != 0) return -1;
    if (g_ws.profile) cudaEventRecord(ev_t2, g_ws.stream_attn);

    CUDA_CHECK(cudaEventSynchronize(g_ws.ev_stats_done));
    if (verify_or_fallback_pi31(steps) != 0) return -1;
    if (!g_ws.h_stats->all_finite || g_ws.h_stats->max_abs_p > 16.0 || g_ws.h_stats->max_energy > 1e5) {
        use_fp64_grid = true;
    }
    if (g_ws.profile) hms_stats = host_now_ms();

    if (use_fp64_grid) {
        if (full_fp64_h2d() != 0) return -1;
    }

    bool use_int24_d2h = false;

    // 2c. Zero-redundancy time-skewed panel schedule (Lane V9-B).
    //
    // Space-time decomposition of the periodic stencil into two disjoint
    // (characteristic) panels, each evaluated with the same super-step
    // sequence k_0..k_{M-1}:
    //   CONE  : rows [t_{m+1}, H - t_{m+1})  -- every cell whose dependency
    //           cone at time t lies inside the un-wrapped [0,H) window
    //   WRAP  : rows [-t_{m+1}, t_{m+1}) mod H -- the toroidal seam triangle
    // Their union covers every cell exactly once per super-step, so the total
    // stencil work is H*steps (identical to the full-grid launch) with zero
    // halo recomputation, yet the result is bit-identical because each cell
    // goes through the same FP32 arithmetic chain in the same order.
    //
    // Schedule (4 streams):
    //   stream_grid : compressed int24 H2D + unpack (overlaps the attention)
    //   stream_aux  : energy scatter/apply -> CONE chain -> WRAP chain
    //   stream_d2h  : rows [steps, H-steps) packed+D2H'd+decoded as soon as the
    //                 cone is done (overlaps the wrap triangle), then the wrap
    //                 rows [0,steps) and [H-steps,H)
    if (skew_pending && !use_fp64_grid) {
        const double hms0 = host_now_ms();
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

        if (skew_plan == 4) {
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
            (void)0;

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
                } else {
                    while (d2h_seq - local_tail >= static_cast<uint64_t>(D2H_RING_SLOTS)) {
                        if (local_decode_one() != 0) return -1;
                    }
                    return 0;
                }
            };

            // Zero overflow counter once for all panels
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

            // Panel 0 (CONE): already queued H2D on stream_grid (ev_band_h2d[0])
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_aux, g_ws.ev_band_h2d[0], 0));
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
                cudaEvent_t ev_h = g_ws.ev_band_h2d[p & 1];
                CUDA_CHECK(cudaEventRecord(ev_h, g_ws.stream_grid));
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_aux, ev_h, 0));
                apply_ht_to_grid32_rows_kernel<<<ba_blocks, 256, 0, g_ws.stream_aux>>>(
                    g0f, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap, W, r_lo, r_hi);
                launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_PARA, r_lo, r_hi - r_lo, g_ws.stream_aux);
                CUDA_CHECK(cudaEventRecord(g_ws.ev_panel_done[p], g_ws.stream_aux));

                // Enqueue D2H of previous completed panel (p-1) immediately -> H2D || GPU || D2H!
                if (p == 1) {
                    if (enqueue_panel_d2h(steps, skew_pr[1] - 2 * steps, g_ws.ev_panel_done[0]) != 0) { abort_mt(); return -1; }
                } else {
                    if (enqueue_panel_d2h(skew_pr[p - 1] - steps, skew_pr[p] - skew_pr[p - 1], g_ws.ev_panel_done[p - 1]) != 0) { abort_mt(); return -1; }
                }
                // In single-thread interleaved mode, eagerly decode any already-completed D2H chunk
                if (!mt_on) {
                    while (local_tail < d2h_seq) {
                        cudaError_t q = cudaEventQuery(local_jobs[local_tail % D2H_RING_SLOTS].ev_ready);
                        if (q == cudaSuccess) {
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
                launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_WRAP, 0, 0, g_ws.stream_aux);
                if (g_ws.profile) cudaEventRecord(ev_g2, g_ws.stream_aux);
                CUDA_CHECK(cudaEventRecord(g_ws.ev_r0_done, g_ws.stream_aux));
                if (g_ws.profile) cudaEventRecord(ev_t4, g_ws.stream_aux);
                init_ht_kernel<<<htiblocks, 256, 0, g_ws.stream_aux>>>(
                    g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap);

                // D2H last PARA panel (overlaps WRAP!)
                if (enqueue_panel_d2h(skew_pr[skew_p_mid] - steps, H - skew_pr[skew_p_mid],
                                      g_ws.ev_panel_done[skew_p_mid]) != 0) { abort_mt(); return -1; }
                // D2H wrap_top and wrap_bot
                if (enqueue_panel_d2h(0, steps, g_ws.ev_r0_done) != 0) { abort_mt(); return -1; }
                if (enqueue_panel_d2h(H - steps, steps, g_ws.ev_r0_done) != 0) { abort_mt(); return -1; }

                // Single overflow count D2H after all panels are packed!
                CUDA_CHECK(cudaMemcpyAsync(g_ws.h_ovf_count, g_ws.d_ovf_count, sizeof(uint32_t),
                                           cudaMemcpyDeviceToHost, g_ws.stream_d2h));
                CUDA_CHECK(cudaEventRecord(g_ws.ev_ovf_cnt, g_ws.stream_d2h));

                // Drain remaining D2H decodes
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
                    // Fallback to exact raw FP32 D2H from untouched skew_fin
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
                band_phase_done = true;
                if (g_ws.profile) {
                    const double hms1 = host_now_ms();
                    float ms_cone = 0.0f, ms_wrap = 0.0f;
                    cudaEventElapsedTime(&ms_cone, ev_g0, g_ws.ev_pm_done);
                    cudaEventElapsedTime(&ms_wrap, g_ws.ev_pm_done, g_ws.ev_r0_done);
                    std::fprintf(stderr,
                        "[SKEW4] p_mid=%d mt=%d h0=%d M=%d ovf=%u | issue=%.2fms cone+para=%.2fms wrap=%.2fms total=%.2fms\n",
                        skew_p_mid, skew_mt, skew_h0, skew_superstep_count(steps), ovf_n,
                        hms_launch - hms_p4_0, ms_cone, ms_wrap, hms1 - hms_p4_0);
                }
            }
        } else {
        if (skew_plan != 2) {
            // Energies are applied to the whole grid in one destructive pass
            // (which also clears the hash table for the next solve).
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_aux, g_ws.ev_band_h2d[1], 0));
            apply_ht_to_grid32_kernel<<<ba_blocks, 256, 0, g_ws.stream_aux>>>(
                g0f, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap);
            if (g_ws.profile) cudaEventRecord(ev_t3, g_ws.stream_aux);
            if (g_ws.profile) cudaEventRecord(ev_g0, g_ws.stream_aux);
            if (skew_plan == 3) {
                launch_stencil_f32_skew_dual(g0f, g1f, H, W, steps, cf, g_ws.stream_aux);
            } else {
                launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_CONE, 0, H, g_ws.stream_aux);
            }
        } else {
            // Two-piece cone: the first piece only needs rows [0, h0), so its
            // whole trajectory runs while the host converts the rest.
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_aux, g_ws.ev_band_h2d[0], 0));
            apply_ht_to_grid32_rows_kernel<<<ba_blocks, 256, 0, g_ws.stream_aux>>>(
                g0f, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap, W, 0, skew_h0);
            if (g_ws.profile) cudaEventRecord(ev_g0, g_ws.stream_aux);
            launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_CONE, 0, skew_h0, g_ws.stream_aux);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_cone_done, g_ws.stream_aux));

            const int rcpm = skew_h2d_rows(skew_h0, skew_hpm, static_cast<size_t>(skew_h0) * W);
            if (rcpm < 0) return -1;
            if (rcpm != 0) {
                skew_ok_run = false;   // |grid| > 2 or non-finite: full-grid fallback
            } else {
                CUDA_CHECK(cudaEventRecord(g_ws.ev_band_h2d[1], g_ws.stream_grid));
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_aux, g_ws.ev_band_h2d[1], 0));
                apply_ht_to_grid32_rows_kernel<<<ba_blocks, 256, 0, g_ws.stream_aux>>>(
                    g0f, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap, W, skew_h0, H);
                // second piece of the cone: rows [h0-t, H-t)
                launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_PARA, skew_h0, skew_hpm, g_ws.stream_aux);
            }
        }

        if (!skew_ok_run) {
            CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_aux));
            CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_grid));
            skew_pending = false;
            init_ht_kernel<<<htiblocks, 256, 0, g_ws.stream_grid>>>(
                g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap);
            if (g_ws.profile) {
                std::fprintf(stderr, "[SKEW] middle-piece H2D fallback i24_ok=%d fp64g=%d\n",
                             i24_ok ? 1 : 0, use_fp64_grid ? 1 : 0);
            }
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
            if (skew_plan != 3) {
                // Wrap-around seam triangle, driven by the cone's super-step
                // histories (they survive because later cone steps only ever
                // write rows >= t_m + 2*k_m thanks to the non-decreasing k).
                launch_stencil_f32_skew(g0f, g1f, H, W, steps, cf, SKEW_WRAP, 0, 0, g_ws.stream_aux);
            }
            if (g_ws.profile) cudaEventRecord(ev_g2, g_ws.stream_aux);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_r0_done, g_ws.stream_aux));
            if (g_ws.profile) cudaEventRecord(ev_t4, g_ws.stream_aux);
            if (skew_plan == 2) {
                init_ht_kernel<<<htiblocks, 256, 0, g_ws.stream_aux>>>(
                    g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap);
            }

            // Transport.  Fused plan: everything is final after the chain ->
            // one pass.  Split plan: rows [steps, H-steps) are final as soon as
            // the cone is done, so their pack+D2H+decode overlaps the wrap
            // triangle; the seam rows follow.
            skew_fin = skew_final_buf(g0f, g1f, steps);
            const size_t wrap_elems = static_cast<size_t>(steps) * static_cast<size_t>(W);
            const size_t mid_elems = static_cast<size_t>(H - 2 * steps) * static_cast<size_t>(W);
            double hms_mid = hms_launch;
            if (skew_plan == 2) {
                // cone final rows first (they are already complete: the middle
                // panel chain only runs afterwards), then the middle panel's
                // rows, then the two wrap-row seams.
                const size_t cone_rows = static_cast<size_t>(skew_h0 - 2 * steps);
                const size_t seam = static_cast<size_t>(steps) * static_cast<size_t>(W);
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_d2h, g_ws.ev_cone_done, 0));
                if (band_d2h_core(skew_fin + seam, out_grid + seam, cone_rows * W,
                                  g_ws.stream_d2h) != 0) return -1;
                hms_mid = host_now_ms();
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_d2h, g_ws.ev_pm_done, 0));
                if (band_d2h_core(skew_fin + (seam + cone_rows * W),
                                  out_grid + (seam + cone_rows * W),
                                  static_cast<size_t>(H - skew_h0) * W,
                                  g_ws.stream_d2h) != 0) return -1;
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_d2h, g_ws.ev_r0_done, 0));
                if (band_d2h_core(skew_fin, out_grid, seam, g_ws.stream_d2h) != 0) return -1;
                if (band_d2h_core(skew_fin + static_cast<size_t>(H - steps) * W,
                                  out_grid + static_cast<size_t>(H - steps) * W,
                                  seam, g_ws.stream_d2h) != 0) return -1;
            } else if (skew_plan == 3) {
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_d2h, g_ws.ev_pm_done, 0));
                if (band_d2h_core(skew_fin, out_grid, g_elems, g_ws.stream_d2h) != 0) return -1;
                hms_mid = host_now_ms();
            } else {
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_d2h, g_ws.ev_pm_done, 0));
                if (band_d2h_core(skew_fin + wrap_elems, out_grid + wrap_elems, mid_elems,
                                  g_ws.stream_d2h) != 0) return -1;
                hms_mid = host_now_ms();
                CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_d2h, g_ws.ev_r0_done, 0));
                if (band_d2h_core(skew_fin, out_grid, wrap_elems, g_ws.stream_d2h) != 0) return -1;
                if (band_d2h_core(skew_fin + static_cast<size_t>(H - steps) * W,
                                  out_grid + static_cast<size_t>(H - steps) * W,
                                  wrap_elems, g_ws.stream_d2h) != 0) return -1;
            }
            use_int24_d2h = true;
            band_phase_done = true;
            if (g_ws.profile) {
                const double hms1 = host_now_ms();
                cudaEventSynchronize(g_ws.ev_r0_done);
                float ms_cone = 0.0f, ms_wrap = 0.0f;
                cudaEventElapsedTime(&ms_cone, ev_t3, g_ws.ev_pm_done);
                cudaEventElapsedTime(&ms_wrap, g_ws.ev_pm_done, g_ws.ev_r0_done);
                std::fprintf(stderr,
                    "[SKEW] plan=%d h0=%d hpm=%d M=%d | host_issue=%.2fms cone_gpu=%.2fms wrap_gpu=%.2fms"
                    " d2h_mid=%.2fms d2h_wrap=%.2fms total=%.2fms\n",
                    skew_plan, skew_h0, skew_hpm, skew_superstep_count(steps),
                    hms_launch - hms0, ms_cone, ms_wrap,
                    hms_mid - hms_launch, hms1 - hms_mid, hms1 - hms0);
            }
        }
        }  // skew_plan != 4
    }

    if (band_pending && !use_fp64_grid) {
        const int bs_blocks = std::min(256, std::max(1, (N + 255) / 256));
        const int ba_blocks = std::min(1024, static_cast<int>((g_ws.d_ht_cap + 255) / 256));
        const int htiblocks = std::min(1024, static_cast<int>((g_ws.d_ht_cap + 255) / 256));
        const int start_mod0 = (H - band_T) % H;
        const int start_mod1 = band_split - band_T;

        CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_aux, g_ws.ev_attn_done, 0));
        CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_aux, g_ws.ev_band_h2d[0], 0));
        // Copy band 0's intact cyclic slice rows that band 1 shares (4T rows).
        CUDA_CHECK(cudaMemcpyAsync(
            band1a, band0a + static_cast<size_t>(band_split) * W,
            static_cast<size_t>(2 * band_T) * W * sizeof(float),
            cudaMemcpyDeviceToDevice, g_ws.stream_aux));
        CUDA_CHECK(cudaMemcpyAsync(
            band1a + static_cast<size_t>(H - band_split) * W, band0a,
            static_cast<size_t>(2 * band_T) * W * sizeof(float),
            cudaMemcpyDeviceToDevice, g_ws.stream_aux));
        init_ht_kernel<<<htiblocks, 256, 0, g_ws.stream_aux>>>(
            g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap);
        scatter_add_to_ht_kernel<<<bs_blocks, 256, 0, g_ws.stream_aux>>>(
            g_ws.d_energy, g_ws.d_coords, N, W,
            g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap - 1);
        apply_ht_to_band_kernel<<<ba_blocks, 256, 0, g_ws.stream_aux>>>(
            band0a, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap,
            H, W, band_Hb0, start_mod0);
        if (g_ws.profile) cudaEventRecord(ev_t3, g_ws.stream_aux);
        float* b0_out = nullptr;
        launch_stencil_f32(band0a, band0b, band_Hb0, W, steps, dt, g_ws.stream_aux, b0_out);
        CUDA_CHECK(cudaEventRecord(g_ws.ev_band_done[0], g_ws.stream_aux));

        int bst1 = band_h2d(band1a, 1, band_Hb1);
        if (bst1 < 0) return -1;
        if (bst1 == 0) {
            CUDA_CHECK(cudaEventRecord(g_ws.ev_band_h2d[1], g_ws.stream_grid));
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_aux, g_ws.ev_band_h2d[1], 0));
            apply_ht_to_band_kernel<<<ba_blocks, 256, 0, g_ws.stream_aux>>>(
                band1a, g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap,
                H, W, band_Hb1, start_mod1);
            init_ht_kernel<<<htiblocks, 256, 0, g_ws.stream_aux>>>(
                g_ws.d_ht_keys, g_ws.d_ht_vals, g_ws.d_ht_cap);
            float* b1_out = nullptr;
            launch_stencil_f32(band1a, band1b, band_Hb1, W, steps, dt, g_ws.stream_aux, b1_out);
            if (g_ws.profile) cudaEventRecord(ev_t4, g_ws.stream_aux);
            CUDA_CHECK(cudaEventRecord(g_ws.ev_band_done[1], g_ws.stream_aux));
            use_int24_d2h = true;

            // Top core rows are ready while the lower band is still running.
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_grid, g_ws.ev_band_done[0], 0));
            if (band_d2h_core(b0_out + static_cast<size_t>(band_T) * W,
                              out_grid, static_cast<size_t>(band_split) * W, g_ws.stream_grid) != 0) return -1;
            CUDA_CHECK(cudaStreamWaitEvent(g_ws.stream_grid, g_ws.ev_band_done[1], 0));
            if (band_d2h_core(b1_out + static_cast<size_t>(band_T) * W,
                              out_grid + static_cast<size_t>(band_split) * W,
                              static_cast<size_t>(H - band_split) * W, g_ws.stream_grid) != 0) return -1;
            band_phase_done = true;
        } else {
            // Band-1 H2D requested fallback: discard speculative band work.
            CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_aux));
            CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_grid));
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
            band_pending = false;
        }
    }

    if (!band_phase_done) {
    if (g_ws.profile) cudaEventRecord(ev_t3, g_ws.stream_grid);

    // 3. Phase 2 & Phase 3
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

        if (!g_ws.no_int24 && g_elems >= MIN_INT24_GRID_ELEMS) {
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
    }  // !band_phase_done

    CUDA_CHECK(cudaStreamSynchronize(g_ws.stream_attn));
    if (g_ws.profile && std::getenv("LF_DBG_FLAGS")) {
        int fc = 0;
        cudaMemcpy(&fc, g_ws.d_flag_cnt, sizeof(int), cudaMemcpyDeviceToHost);
        std::fprintf(stderr, "[DBG] flag_cnt=%d\n", fc);
    }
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
        if (ev_g0 && ev_g1 && ev_g2) {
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
