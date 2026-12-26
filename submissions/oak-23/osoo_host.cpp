#include "osoo_flow.h"
#include "osoo_codec.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>

namespace {

static constexpr int MAX_POOL_THREADS = 4;
static constexpr size_t D2H_RING_CAP = 16;  // power of 2

using BatchFn = void (*)(void* ctx, int tid, int nthreads);

struct PoolState {
    bool initialized = false;
    int nthreads = 1;
    std::vector<int> allowed_cpus;
    std::vector<std::thread> workers;

    OsooWorkerInitFn worker_init_fn = nullptr;
    void* init_ctx = nullptr;
    OsooEventReadyFn ev_ready_fn = nullptr;

    std::mutex work_mtx;
    std::condition_variable work_cv;
    std::atomic<bool> stop{false};
    std::atomic<bool> active_solve{false};

    // Parallel batch dispatch (main thread tid=0 + workers tid=1..batch_nt-1).
    std::atomic<uint64_t> batch_epoch{0};
    BatchFn batch_fn = nullptr;
    void* batch_ctx = nullptr;
    int batch_nt = 1;
    std::atomic<int> batch_done{0};

    // Lock-free SPSC/MPMC D2H decode ring with per-slot ownership tracking.
    // Dedicated D2H poller when active (or shared when no batch running).
    OsooD2HJob d2h_ring[D2H_RING_CAP] = {};
    std::atomic<uint8_t> slot_busy[D2H_RING_CAP]{};
    std::atomic<uint64_t> d2h_head{0};
    std::atomic<uint64_t> d2h_claim{0};
    std::atomic<uint64_t> d2h_done{0};
    std::atomic<bool> d2h_abort_flag{false};
    std::atomic<bool> d2h_err_flag{false};
};

static PoolState g_pool;

static void pin_current_thread(int cpu_id) {
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static bool try_process_one_d2h_job() {
    uint64_t claim = g_pool.d2h_claim.load(std::memory_order_acquire);
    const uint64_t head = g_pool.d2h_head.load(std::memory_order_acquire);
    if (claim >= head) return false;

    const OsooD2HJob& peek = g_pool.d2h_ring[claim & (D2H_RING_CAP - 1)];
    if (!g_pool.d2h_abort_flag.load(std::memory_order_acquire) && g_pool.ev_ready_fn) {
        const int r = g_pool.ev_ready_fn(peek.ev_handle);
        if (r == 0) return false;  // Not ready yet; let caller keep spinning or do batch work
        if (r < 0) {
            if (g_pool.d2h_claim.compare_exchange_strong(claim, claim + 1, std::memory_order_acq_rel)) {
                const uint8_t sl = g_pool.d2h_ring[claim & (D2H_RING_CAP - 1)].slot;
                g_pool.d2h_err_flag.store(true, std::memory_order_release);
                g_pool.slot_busy[sl].store(0, std::memory_order_release);
                g_pool.d2h_done.fetch_add(1, std::memory_order_release);
            }
            return true;
        }
    }

    if (!g_pool.d2h_claim.compare_exchange_strong(claim, claim + 1, std::memory_order_acq_rel)) {
        return false;
    }

    const OsooD2HJob job = g_pool.d2h_ring[claim & (D2H_RING_CAP - 1)];
    if (!g_pool.d2h_abort_flag.load(std::memory_order_acquire)) {
        if (job.is_f32) {
            osoo_decode_f32_to_f64_serial(
                static_cast<const float*>(job.src), job.dst, job.n_elems, job.use_nt != 0);
        } else {
            osoo_decode_c20_to_f64_serial(
                static_cast<const uint8_t*>(job.src), job.dst, job.n_elems, job.use_nt != 0);
        }
    }
    g_pool.slot_busy[job.slot].store(0, std::memory_order_release);
    g_pool.d2h_done.fetch_add(1, std::memory_order_release);
    return true;
}

static void worker_main(int tid) {
    if (tid < static_cast<int>(g_pool.allowed_cpus.size())) {
        pin_current_thread(g_pool.allowed_cpus[tid]);
    }
    if (g_pool.worker_init_fn) {
        g_pool.worker_init_fn(g_pool.init_ctx);
    }

    uint64_t seen_epoch = 0;
    while (true) {
        if (g_pool.stop.load(std::memory_order_acquire)) return;

        const uint64_t ep = g_pool.batch_epoch.load(std::memory_order_acquire);
        if (ep != seen_epoch) {
            seen_epoch = ep;
            const int bnt = g_pool.batch_nt;
            if (tid < bnt) {
                g_pool.batch_fn(g_pool.batch_ctx, tid, bnt);
                g_pool.batch_done.fetch_add(1, std::memory_order_release);
            }
            continue;
        }
        if (g_pool.d2h_claim.load(std::memory_order_acquire) <
            g_pool.d2h_head.load(std::memory_order_acquire)) {
            if (!try_process_one_d2h_job()) _mm_pause();
            continue;
        }

        if (g_pool.active_solve.load(std::memory_order_acquire)) {
            _mm_pause();
            continue;
        }

        // Sleep at 0% CPU when outside osoo_solve and neither batch nor D2H work is pending!
        std::unique_lock<std::mutex> lk(g_pool.work_mtx);
        g_pool.work_cv.wait(lk, [&]() {
            return g_pool.stop.load(std::memory_order_acquire) ||
                   g_pool.active_solve.load(std::memory_order_acquire) ||
                   g_pool.batch_epoch.load(std::memory_order_acquire) != seen_epoch ||
                   g_pool.d2h_claim.load(std::memory_order_acquire) <
                       g_pool.d2h_head.load(std::memory_order_acquire);
        });
    }
}

static void pool_shutdown_atexit() {
    if (!g_pool.initialized) return;
    {
        std::lock_guard<std::mutex> lk(g_pool.work_mtx);
        g_pool.stop.store(true, std::memory_order_release);
    }
    g_pool.work_cv.notify_all();
    for (auto& w : g_pool.workers) {
        if (w.joinable()) w.join();
    }
    g_pool.workers.clear();
    g_pool.initialized = false;
}

static void run_parallel(BatchFn fn, void* ctx, int req_threads) {
    int nt = std::min(req_threads, g_pool.nthreads);
    if (nt <= 1 || !g_pool.initialized) {
        fn(ctx, 0, 1);
        return;
    }
    g_pool.batch_fn = fn;
    g_pool.batch_ctx = ctx;
    g_pool.batch_nt = nt;
    g_pool.batch_done.store(0, std::memory_order_relaxed);
    const uint64_t next_ep = g_pool.batch_epoch.load(std::memory_order_relaxed) + 1;
    if (g_pool.active_solve.load(std::memory_order_relaxed)) {
        g_pool.batch_epoch.store(next_ep, std::memory_order_release);
    } else {
        {
            std::lock_guard<std::mutex> lk(g_pool.work_mtx);
            g_pool.batch_epoch.store(next_ep, std::memory_order_release);
        }
        g_pool.work_cv.notify_all();
    }

    fn(ctx, 0, nt);
    g_pool.batch_done.fetch_add(1, std::memory_order_release);
    while (g_pool.batch_done.load(std::memory_order_acquire) < nt) {
        _mm_pause();
    }
}

static inline int32_t clamp_i24_double(double v) {
    if (v >= osoo_codec::I24_RANGE) return 8388607;
    if (v <= -osoo_codec::I24_RANGE) return -8388607;
    long q = std::lrint(v * osoo_codec::I24_Q_SCALE);
    if (q > 8388607) return 8388607;
    if (q < -8388607) return -8388607;
    return static_cast<int32_t>(q);
}

static inline void store_i24_scalar(uint8_t* p, int32_t q) {
    uint32_t u = static_cast<uint32_t>(q);
    p[0] = static_cast<uint8_t>(u & 0xFFu);
    p[1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((u >> 16) & 0xFFu);
}

static void encode_i24_range(
    const double* src,
    uint8_t* dst3,
    size_t n,
    double* out_max_abs,
    int* out_all_finite,
    bool want_nt) {
    const __m256i abs_mask = _mm256_set1_epi64x(0x7fffffffffffffffLL);
    const __m256i exp_mask = _mm256_set1_epi64x(0x7ff0000000000000LL);
    const __m256d vqscale = _mm256_set1_pd(osoo_codec::I24_Q_SCALE);
    const __m128i vmin_q = _mm_set1_epi32(-8388607);
    const __m128i vmax_q = _mm_set1_epi32(8388607);
    const __m128i pack_mask = _mm_setr_epi8(
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);

    const size_t n16 = n >> 4;
    const bool nt_store = want_nt && ((reinterpret_cast<uintptr_t>(dst3) & 15u) == 0);

    __m256d vmax = _mm256_setzero_pd();
    __m256i vbad = _mm256_setzero_si256();

    for (size_t g = 0; g < n16; ++g) {
        const size_t i = g << 4;
        __m128i q[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            __m256d d0 = _mm256_loadu_pd(src + i + 4 * k);
            __m256i i0 = _mm256_castpd_si256(d0);
            vbad = _mm256_or_si256(
                vbad, _mm256_cmpeq_epi64(_mm256_and_si256(i0, exp_mask), exp_mask));
            vmax = _mm256_max_pd(
                vmax, _mm256_castsi256_pd(_mm256_and_si256(i0, abs_mask)));
            q[k] = _mm_max_epi32(
                vmin_q,
                _mm_min_epi32(
                    vmax_q,
                    _mm256_cvtpd_epi32(_mm256_mul_pd(d0, vqscale))));
        }
        __m128i s0 = _mm_shuffle_epi8(q[0], pack_mask);
        __m128i s1 = _mm_shuffle_epi8(q[1], pack_mask);
        __m128i s2 = _mm_shuffle_epi8(q[2], pack_mask);
        __m128i s3 = _mm_shuffle_epi8(q[3], pack_mask);
        __m128i o0 = _mm_or_si128(s0, _mm_slli_si128(s1, 12));
        __m128i o1 = _mm_or_si128(_mm_srli_si128(s1, 4), _mm_slli_si128(s2, 8));
        __m128i o2 = _mm_or_si128(_mm_srli_si128(s2, 8), _mm_slli_si128(s3, 4));
        uint8_t* p = dst3 + i * 3;
        if (nt_store) {
            _mm_stream_si128(reinterpret_cast<__m128i*>(p), o0);
            _mm_stream_si128(reinterpret_cast<__m128i*>(p + 16), o1);
            _mm_stream_si128(reinterpret_cast<__m128i*>(p + 32), o2);
        } else {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p), o0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 16), o1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 32), o2);
        }
    }
    if (nt_store) _mm_sfence();

    int finite = (_mm256_movemask_pd(_mm256_castsi256_pd(vbad)) == 0) ? 1 : 0;
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, vmax);
    double lmax = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));

    size_t i = n16 << 4;
    for (; i + 4 <= n; i += 4) {
        __m256d d0 = _mm256_loadu_pd(src + i);
        __m256i i0 = _mm256_castpd_si256(d0);
        if (_mm256_movemask_pd(_mm256_castsi256_pd(
                _mm256_cmpeq_epi64(_mm256_and_si256(i0, exp_mask), exp_mask))) != 0) {
            finite = 0;
        }
        __m256d a0 = _mm256_castsi256_pd(_mm256_and_si256(i0, abs_mask));
        _mm256_store_pd(tmp, a0);
        lmax = std::max(lmax, std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3])));
        __m128i qi = _mm_max_epi32(
            vmin_q,
            _mm_min_epi32(vmax_q, _mm256_cvtpd_epi32(_mm256_mul_pd(d0, vqscale))));
        __m128i sh = _mm_shuffle_epi8(qi, pack_mask);
        alignas(16) uint8_t t[16];
        _mm_store_si128(reinterpret_cast<__m128i*>(t), sh);
        std::memcpy(dst3 + i * 3, t, 12);
    }
    for (; i < n; ++i) {
        double v = src[i];
        if (!std::isfinite(v)) {
            finite = 0;
            store_i24_scalar(dst3 + i * 3, 0);
        } else {
            lmax = std::max(lmax, std::fabs(v));
            store_i24_scalar(dst3 + i * 3, clamp_i24_double(v));
        }
    }

    *out_max_abs = lmax;
    *out_all_finite = finite;
}

static void encode_f32_range(
    const double* src,
    float* dst,
    size_t n,
    double* out_max_abs,
    int* out_all_finite) {
    const __m256i abs_mask = _mm256_set1_epi64x(0x7fffffffffffffffLL);
    const __m256i exp_mask = _mm256_set1_epi64x(0x7ff0000000000000LL);
    const size_t vec_end = n & ~static_cast<size_t>(7);
    __m256d vmax = _mm256_setzero_pd();
    __m256i vbad = _mm256_setzero_si256();

    for (size_t i = 0; i < vec_end; i += 8) {
        __m256d d0 = _mm256_loadu_pd(src + i);
        __m256d d1 = _mm256_loadu_pd(src + i + 4);
        __m256i i0 = _mm256_castpd_si256(d0);
        __m256i i1 = _mm256_castpd_si256(d1);
        __m256i inf0 = _mm256_cmpeq_epi64(_mm256_and_si256(i0, exp_mask), exp_mask);
        __m256i inf1 = _mm256_cmpeq_epi64(_mm256_and_si256(i1, exp_mask), exp_mask);
        vbad = _mm256_or_si256(vbad, _mm256_or_si256(inf0, inf1));
        __m256d a0 = _mm256_castsi256_pd(_mm256_and_si256(i0, abs_mask));
        __m256d a1 = _mm256_castsi256_pd(_mm256_and_si256(i1, abs_mask));
        vmax = _mm256_max_pd(vmax, _mm256_max_pd(a0, a1));
        _mm_storeu_ps(dst + i, _mm256_cvtpd_ps(d0));
        _mm_storeu_ps(dst + i + 4, _mm256_cvtpd_ps(d1));
    }
    int finite = (_mm256_movemask_pd(_mm256_castsi256_pd(vbad)) == 0) ? 1 : 0;
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, vmax);
    double lmax = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
    for (size_t i = vec_end; i < n; ++i) {
        double v = src[i];
        if (!std::isfinite(v)) {
            finite = 0;
        } else {
            lmax = std::max(lmax, std::fabs(v));
        }
        dst[i] = static_cast<float>(v);
    }
    *out_max_abs = lmax;
    *out_all_finite = finite;
}

static void stream_copy_range(char* d0, const char* s0, size_t bytes, bool use_nt) {
    if (!use_nt || bytes < 131072) {
        std::memcpy(d0, s0, bytes);
        return;
    }
    const size_t mis = static_cast<size_t>(reinterpret_cast<uintptr_t>(d0) & 31u);
    const size_t prefix = mis ? std::min(bytes, 32 - mis) : 0;
    if (prefix) std::memcpy(d0, s0, prefix);
    const size_t rem = bytes - prefix;
    const size_t nvec = rem >> 5;
    const size_t vec_bytes = nvec << 5;
    char* dv = d0 + prefix;
    const char* sv = s0 + prefix;
    size_t i = 0;
    for (; i + 4 <= nvec; i += 4) {
        const size_t o = i << 5;
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sv + o));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sv + o + 32));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sv + o + 64));
        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sv + o + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dv + o), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dv + o + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dv + o + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dv + o + 96), v3);
    }
    for (; i < nvec; ++i) {
        const size_t o = i << 5;
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dv + o),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sv + o)));
    }
    _mm_sfence();
    const size_t tail = rem - vec_bytes;
    if (tail) std::memcpy(dv + vec_bytes, sv + vec_bytes, tail);
}

}  // namespace

void osoo_pool_init(OsooWorkerInitFn worker_init_fn, void* init_ctx, OsooEventReadyFn ev_ready_fn) {
    if (g_pool.initialized) return;
    g_pool.worker_init_fn = worker_init_fn;
    g_pool.init_ctx = init_ctx;
    g_pool.ev_ready_fn = ev_ready_fn;

    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::vector<int> raw_cpus;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &mask)) raw_cpus.push_back(c);
        }
    }
    // Order distinct physical cores (c & 15 on 16-core Threadripper) first before SMT siblings.
    g_pool.allowed_cpus.clear();
    uint32_t seen_phys = 0u;
    std::vector<int> smt_siblings;
    for (int c : raw_cpus) {
        uint32_t bit = 1u << (c & 15);
        if ((seen_phys & bit) == 0u) {
            seen_phys |= bit;
            g_pool.allowed_cpus.push_back(c);
        } else {
            smt_siblings.push_back(c);
        }
    }
    for (int c : smt_siblings) g_pool.allowed_cpus.push_back(c);

    int avail = static_cast<int>(g_pool.allowed_cpus.size());
    if (avail <= 0) avail = 1;
    int nt = 1;
    if (const char* env_nt = std::getenv("OSOO_THREADS")) {
        int s = std::atoi(env_nt);
        int max_nt = std::min(avail, MAX_POOL_THREADS);
        if (const char* sc = std::getenv("SLURM_CPUS_PER_TASK")) {
            int sl = std::atoi(sc);
            if (sl > 0) max_nt = std::min(max_nt, sl);
        }
        if (s >= 1 && s <= max_nt) nt = s;
    }
    g_pool.nthreads = nt;
    g_pool.stop.store(false, std::memory_order_relaxed);
    g_pool.batch_epoch.store(0, std::memory_order_relaxed);

    if (!g_pool.allowed_cpus.empty() && nt > 1) {
        pin_current_thread(g_pool.allowed_cpus[0]);
    }
    for (int t = 1; t < nt; ++t) {
        g_pool.workers.emplace_back(worker_main, t);
    }
    g_pool.initialized = true;
    std::atexit(pool_shutdown_atexit);
}

int osoo_pool_num_threads() {
    return g_pool.nthreads;
}

void osoo_pool_begin_solve() {
    if (!g_pool.initialized || g_pool.nthreads <= 1) return;
    {
        std::lock_guard<std::mutex> lk(g_pool.work_mtx);
        g_pool.active_solve.store(true, std::memory_order_release);
    }
    g_pool.work_cv.notify_all();
}

void osoo_pool_end_solve() {
    if (!g_pool.initialized || g_pool.nthreads <= 1) return;
    g_pool.active_solve.store(false, std::memory_order_release);
}

void osoo_d2h_reset() {
    g_pool.d2h_head.store(0, std::memory_order_relaxed);
    g_pool.d2h_claim.store(0, std::memory_order_relaxed);
    g_pool.d2h_done.store(0, std::memory_order_relaxed);
    g_pool.d2h_abort_flag.store(false, std::memory_order_relaxed);
    g_pool.d2h_err_flag.store(false, std::memory_order_relaxed);
    for (size_t i = 0; i < D2H_RING_CAP; ++i) {
        g_pool.slot_busy[i].store(0, std::memory_order_relaxed);
    }
}

int osoo_d2h_acquire_slot(int slot) {
    while (g_pool.slot_busy[slot].load(std::memory_order_acquire) != 0) {
        if (g_pool.d2h_err_flag.load(std::memory_order_acquire)) return -1;
        if (!try_process_one_d2h_job()) _mm_pause();
    }
    if (g_pool.d2h_err_flag.load(std::memory_order_acquire)) return -1;
    g_pool.slot_busy[slot].store(1, std::memory_order_release);
    return 0;
}

int osoo_d2h_push(const OsooD2HJob& job) {
    uint64_t head = g_pool.d2h_head.load(std::memory_order_relaxed);
    while (head - g_pool.d2h_done.load(std::memory_order_acquire) >= D2H_RING_CAP) {
        if (!try_process_one_d2h_job()) _mm_pause();
    }
    if (g_pool.d2h_err_flag.load(std::memory_order_acquire)) return -1;
    g_pool.d2h_ring[head & (D2H_RING_CAP - 1)] = job;
    if (g_pool.nthreads <= 1 || g_pool.active_solve.load(std::memory_order_relaxed)) {
        g_pool.d2h_head.store(head + 1, std::memory_order_release);
    } else {
        {
            std::lock_guard<std::mutex> lk(g_pool.work_mtx);
            g_pool.d2h_head.store(head + 1, std::memory_order_release);
        }
        g_pool.work_cv.notify_one();
    }
    return 0;
}

int osoo_d2h_drain() {
    const uint64_t head = g_pool.d2h_head.load(std::memory_order_acquire);
    while (g_pool.d2h_done.load(std::memory_order_acquire) < head) {
        if (!try_process_one_d2h_job()) _mm_pause();
    }
    return g_pool.d2h_err_flag.load(std::memory_order_acquire) ? -1 : 0;
}

void osoo_d2h_abort() {
    if (g_pool.nthreads <= 1) {
        g_pool.d2h_abort_flag.store(true, std::memory_order_release);
    } else {
        {
            std::lock_guard<std::mutex> lk(g_pool.work_mtx);
            g_pool.d2h_abort_flag.store(true, std::memory_order_release);
        }
        g_pool.work_cv.notify_all();
    }
    const uint64_t head = g_pool.d2h_head.load(std::memory_order_acquire);
    while (g_pool.d2h_done.load(std::memory_order_acquire) < head) {
        if (!try_process_one_d2h_job()) _mm_pause();
    }
}

bool osoo_d2h_has_error() {
    return g_pool.d2h_err_flag.load(std::memory_order_acquire);
}

uint64_t osoo_d2h_pending_count() {
    return g_pool.d2h_head.load(std::memory_order_acquire) -
           g_pool.d2h_done.load(std::memory_order_acquire);
}

void osoo_scan_matrix_f64(
    const double* src,
    size_t n,
    double* out_max_abs,
    int* out_all_finite) {
    if (n == 0) {
        *out_max_abs = 0.0;
        *out_all_finite = 1;
        return;
    }
    const __m256i abs_mask = _mm256_set1_epi64x(0x7fffffffffffffffLL);
    const __m256i exp_mask = _mm256_set1_epi64x(0x7ff0000000000000LL);
    __m256d vmax = _mm256_setzero_pd();
    __m256i vbad = _mm256_setzero_si256();
    const size_t vec_end = n & ~static_cast<size_t>(3);
    for (size_t i = 0; i < vec_end; i += 4) {
        __m256d d0 = _mm256_loadu_pd(src + i);
        __m256i i0 = _mm256_castpd_si256(d0);
        vbad = _mm256_or_si256(vbad, _mm256_cmpeq_epi64(_mm256_and_si256(i0, exp_mask), exp_mask));
        vmax = _mm256_max_pd(vmax, _mm256_castsi256_pd(_mm256_and_si256(i0, abs_mask)));
    }
    int finite = (_mm256_movemask_pd(_mm256_castsi256_pd(vbad)) == 0) ? 1 : 0;
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, vmax);
    double lmax = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
    for (size_t i = vec_end; i < n; ++i) {
        double v = src[i];
        if (!std::isfinite(v)) finite = 0;
        else lmax = std::max(lmax, std::fabs(v));
    }
    *out_max_abs = lmax;
    *out_all_finite = finite;
}

void osoo_mean_p_energy_f64(
    const double* P,
    int N,
    int D,
    double* out_energy_val,
    double* out_max_abs_p,
    int* out_all_finite) {
    if (N <= 0 || D <= 0) {
        *out_energy_val = 0.0;
        *out_max_abs_p = 0.0;
        *out_all_finite = 1;
        return;
    }
    struct MeanCtx {
        const double* P;
        int N, D;
        std::vector<double> sums[MAX_POOL_THREADS];
        double tmax[MAX_POOL_THREADS];
        int tfin[MAX_POOL_THREADS];
    } ctx;
    ctx.P = P;
    ctx.N = N;
    ctx.D = D;
    int nt = (static_cast<size_t>(N) * D >= 32768) ? g_pool.nthreads : 1;
    for (int t = 0; t < nt; ++t) {
        ctx.sums[t].assign(static_cast<size_t>(D), 0.0);
        ctx.tmax[t] = 0.0;
        ctx.tfin[t] = 1;
    }
    auto fn = [](void* p, int tid, int nthreads) {
        auto* c = static_cast<MeanCtx*>(p);
        const int r0 = (c->N * tid) / nthreads;
        const int r1 = (c->N * (tid + 1)) / nthreads;
        const int D = c->D;
        double* acc = c->sums[tid].data();
        const __m256i abs_mask = _mm256_set1_epi64x(0x7fffffffffffffffLL);
        const __m256i exp_mask = _mm256_set1_epi64x(0x7ff0000000000000LL);
        __m256d vmax = _mm256_setzero_pd();
        __m256i vbad = _mm256_setzero_si256();
        const int d_vec = D & ~3;
        int fin = 1;
        double smax = 0.0;
        for (int r = r0; r < r1; ++r) {
            const double* row = c->P + static_cast<size_t>(r) * D;
            for (int d = 0; d < d_vec; d += 4) {
                __m256d v = _mm256_loadu_pd(row + d);
                __m256i iv = _mm256_castpd_si256(v);
                vbad = _mm256_or_si256(vbad, _mm256_cmpeq_epi64(_mm256_and_si256(iv, exp_mask), exp_mask));
                vmax = _mm256_max_pd(vmax, _mm256_castsi256_pd(_mm256_and_si256(iv, abs_mask)));
                __m256d cur = _mm256_loadu_pd(acc + d);
                _mm256_storeu_pd(acc + d, _mm256_add_pd(cur, v));
            }
            for (int d = d_vec; d < D; ++d) {
                double v = row[d];
                if (!std::isfinite(v)) fin = 0;
                else smax = std::max(smax, std::fabs(v));
                acc[d] += v;
            }
        }
        if (_mm256_movemask_pd(_mm256_castsi256_pd(vbad)) != 0) fin = 0;
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, vmax);
        smax = std::max(smax, std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3])));
        c->tmax[tid] = smax;
        c->tfin[tid] = fin;
    };
    run_parallel(fn, &ctx, nt);

    int all_fin = 1;
    double gmax = 0.0;
    for (int t = 0; t < nt; ++t) {
        all_fin &= ctx.tfin[t];
        gmax = std::max(gmax, ctx.tmax[t]);
    }
    const double invN = 1.0 / static_cast<double>(N);
    double energy = 0.0;
    for (int d = 0; d < D; ++d) {
        double s = 0.0;
        for (int t = 0; t < nt; ++t) s += ctx.sums[t][d];
        double u = s * invN;
        energy += u * u;
    }
    if (!std::isfinite(energy)) all_fin = 0;
    *out_energy_val = energy;
    *out_max_abs_p = gmax;
    *out_all_finite = all_fin;
}

void osoo_encode_f64_to_i24_scan(
    const double* src,
    uint8_t* dst3,
    size_t n,
    double* out_max_abs,
    int* out_all_finite,
    int nt_mode) {
    if (n == 0) {
        *out_max_abs = 0.0;
        *out_all_finite = 1;
        return;
    }
    const bool want_nt = (nt_mode == 1) || (nt_mode == 2 && n > 131072);
    const int nt_enc = (osoo_d2h_pending_count() > 0)
                           ? std::max(1, g_pool.nthreads - 1)
                           : g_pool.nthreads;
    if (n < 65536 || nt_enc <= 1) {
        encode_i24_range(src, dst3, n, out_max_abs, out_all_finite, want_nt);
        return;
    }

    struct Ctx {
        const double* src;
        uint8_t* dst3;
        size_t n;
        bool want_nt;
        double tmax[MAX_POOL_THREADS];
        int tfin[MAX_POOL_THREADS];
    } ctx{src, dst3, n, want_nt, {}, {}};

    auto fn = [](void* p, int tid, int nt) {
        auto* c = static_cast<Ctx*>(p);
        // Align chunk boundaries to 64 elements (192 bytes = 3 x 64B cache lines, 16B aligned).
        const size_t total_g64 = c->n >> 6;
        const size_t g0 = (total_g64 * tid) / nt;
        const size_t g1 = (total_g64 * (tid + 1)) / nt;
        const size_t beg = g0 << 6;
        const size_t end = (tid + 1 == nt) ? c->n : (g1 << 6);
        if (beg < end) {
            encode_i24_range(c->src + beg, c->dst3 + beg * 3, end - beg,
                             &c->tmax[tid], &c->tfin[tid], c->want_nt);
        } else {
            c->tmax[tid] = 0.0;
            c->tfin[tid] = 1;
        }
    };
    run_parallel(fn, &ctx, nt_enc);

    double gmax = 0.0;
    int gfin = 1;
    for (int t = 0; t < nt_enc; ++t) {
        gmax = std::max(gmax, ctx.tmax[t]);
        gfin &= ctx.tfin[t];
    }
    *out_max_abs = gmax;
    *out_all_finite = gfin;
}

void osoo_encode_f64_to_f32_scan(
    const double* src,
    float* dst,
    size_t n,
    double* out_max_abs,
    int* out_all_finite) {
    if (n == 0) {
        *out_max_abs = 0.0;
        *out_all_finite = 1;
        return;
    }
    if (n < 65536 || g_pool.nthreads <= 1) {
        encode_f32_range(src, dst, n, out_max_abs, out_all_finite);
        return;
    }
    struct Ctx {
        const double* src;
        float* dst;
        size_t n;
        double tmax[MAX_POOL_THREADS];
        int tfin[MAX_POOL_THREADS];
    } ctx{src, dst, n, {}, {}};

    auto fn = [](void* p, int tid, int nt) {
        auto* c = static_cast<Ctx*>(p);
        const size_t total_g16 = c->n >> 4;
        const size_t beg = ((total_g16 * tid) / nt) << 4;
        const size_t end = (tid + 1 == nt) ? c->n : (((total_g16 * (tid + 1)) / nt) << 4);
        if (beg < end) {
            encode_f32_range(c->src + beg, c->dst + beg, end - beg, &c->tmax[tid], &c->tfin[tid]);
        } else {
            c->tmax[tid] = 0.0;
            c->tfin[tid] = 1;
        }
    };
    run_parallel(fn, &ctx, g_pool.nthreads);

    double gmax = 0.0;
    int gfin = 1;
    for (int t = 0; t < g_pool.nthreads; ++t) {
        gmax = std::max(gmax, ctx.tmax[t]);
        gfin &= ctx.tfin[t];
    }
    *out_max_abs = gmax;
    *out_all_finite = gfin;
}

void osoo_decode_c20_to_f64_serial(
    const uint8_t* src_buf,
    double* dst,
    size_t n,
    bool use_nt) {
    if (n == 0) return;
    const uint32_t* src_w = reinterpret_cast<const uint32_t*>(src_buf);
    const bool nt_store = use_nt && (n >= 16384) &&
                          ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0);
    const __m256 vscale = _mm256_set1_ps(osoo_codec::C20_SCALE_DEC_F);
    const __m256 v05 = _mm256_set1_ps(0.5f);
    const __m256 v01f = _mm256_set1_ps(0.1f);
    const __m256i vb0 = _mm256_set1_epi32(static_cast<int>(osoo_codec::C20_B0));
    const __m256i v8 = _mm256_set1_epi32(8);
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i vmaskf = _mm256_set1_epi32(0xF);
    const __m256i vmask7 = _mm256_set1_epi32(7);
    const __m128i vmask16 = _mm_set1_epi32(0xFFFF);

    const size_t nfull = n >> 3;
    for (size_t g = 0; g < nfull; ++g) {
        const uint32_t* gp = src_w + g * osoo_codec::C20_WORDS_PER_GROUP;
        const uint32_t hi = gp[0];
        const __m128i pair = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 1));
        const __m128i even = _mm_and_si128(pair, vmask16);
        const __m128i odd = _mm_and_si128(_mm_srli_epi32(pair, 16), vmask16);
        const __m128i lo_lo = _mm_unpacklo_epi32(even, odd);
        const __m128i lo_hi = _mm_unpackhi_epi32(even, odd);
        __m256i lowv = _mm256_castsi128_si256(lo_lo);
        lowv = _mm256_inserti128_si256(lowv, lo_hi, 1);
        const __m256i vhi = _mm256_set1_epi32(static_cast<int>(hi));
        const __m256i h = _mm256_and_si256(_mm256_srlv_epi32(vhi, shifts), vmaskf);
        const __m256i mag = _mm256_or_si256(
            lowv, _mm256_slli_epi32(_mm256_and_si256(h, vmask7), 16));
        const size_t base = g << 3;
        const __m256 magf = _mm256_cvtepi32_ps(mag);
        const __m256 prod = _mm256_fmadd_ps(magf, vscale, v05);
        const __m256i delta = _mm256_cvttps_epi32(prod);
        __m256 xm = _mm256_sub_ps(
            _mm256_castsi256_ps(_mm256_add_epi32(delta, vb0)), v01f);
        const __m256i signm = _mm256_slli_epi32(_mm256_and_si256(h, v8), 28);
        xm = _mm256_xor_ps(xm, _mm256_castsi256_ps(signm));
        const __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(xm));
        const __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(xm, 1));
        if (nt_store) {
            _mm256_stream_pd(dst + base, d0);
            _mm256_stream_pd(dst + base + 4, d1);
        } else {
            _mm256_storeu_pd(dst + base, d0);
            _mm256_storeu_pd(dst + base + 4, d1);
        }
    }
    if (nt_store) _mm_sfence();

    for (size_t i = nfull << 3; i < n; ++i) {
        const size_t g = i >> 3;
        const int k = static_cast<int>(i & 7);
        const uint32_t* gp = src_w + g * osoo_codec::C20_WORDS_PER_GROUP;
        const uint32_t hi = gp[0];
        const uint32_t lo = gp[1 + (k >> 1)];
        const uint32_t h = (hi >> (4 * k)) & 0xFu;
        const uint32_t sgn = h >> 3;
        const uint32_t lo16 = (lo >> ((k & 1) * 16)) & 0xFFFFu;
        const uint32_t mag = lo16 | ((h & 0x7u) << 16);
        const uint32_t delta = static_cast<uint32_t>(
            static_cast<float>(mag) * osoo_codec::C20_SCALE_DEC_F + 0.5f);
        const uint32_t ub = osoo_codec::C20_B0 + delta;
        float zf;
        std::memcpy(&zf, &ub, sizeof(zf));
        double x = static_cast<double>(zf - 0.1f);
        if (sgn) x = -x;
        dst[i] = x;
    }
}

void osoo_decode_c20_to_f64(
    const uint8_t* src_buf,
    double* dst,
    size_t n,
    bool use_nt) {
    if (n < 65536 || g_pool.nthreads <= 1) {
        osoo_decode_c20_to_f64_serial(src_buf, dst, n, use_nt);
        return;
    }
    struct Ctx {
        const uint8_t* src_buf;
        double* dst;
        size_t n;
        bool use_nt;
    } ctx{src_buf, dst, n, use_nt};

    auto fn = [](void* p, int tid, int nt) {
        auto* c = static_cast<Ctx*>(p);
        // Align slices to 64 elements (8 c20 groups = 160 B src, 512 B dst = 8 cache lines).
        const size_t total_g64 = c->n >> 6;
        const size_t g0 = (total_g64 * tid) / nt;
        const size_t g1 = (total_g64 * (tid + 1)) / nt;
        const size_t beg = g0 << 6;
        const size_t end = (tid + 1 == nt) ? c->n : (g1 << 6);
        if (beg < end) {
            const size_t src_off = (beg >> 3) * osoo_codec::C20_BYTES_PER_GROUP;
            osoo_decode_c20_to_f64_serial(c->src_buf + src_off, c->dst + beg, end - beg, c->use_nt);
        }
    };
    run_parallel(fn, &ctx, g_pool.nthreads);
}

void osoo_decode_f32_to_f64_serial(
    const float* src,
    double* dst,
    size_t n,
    bool use_nt) {
    if (n == 0) return;
    const bool nt_store = use_nt && (n >= 16384);
    uintptr_t daddr = reinterpret_cast<uintptr_t>(dst);
    const size_t mis = static_cast<size_t>(daddr & 31u);
    const size_t prefix = nt_store ? (mis ? std::min(n, (32 - mis) / sizeof(double)) : 0) : 0;
    const size_t rem = n - prefix;
    const size_t vec_count = rem & ~static_cast<size_t>(7);
    const size_t vec_end = prefix + vec_count;
    for (size_t i = 0; i < prefix; ++i) dst[i] = static_cast<double>(src[i]);
    for (size_t i = prefix; i < vec_end; i += 8) {
        __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(src + i));
        __m256d d1 = _mm256_cvtps_pd(_mm_loadu_ps(src + i + 4));
        if (nt_store) {
            _mm256_stream_pd(dst + i, d0);
            _mm256_stream_pd(dst + i + 4, d1);
        } else {
            _mm256_storeu_pd(dst + i, d0);
            _mm256_storeu_pd(dst + i + 4, d1);
        }
    }
    if (nt_store && vec_count > 0) _mm_sfence();
    for (size_t i = vec_end; i < n; ++i) dst[i] = static_cast<double>(src[i]);
}

void osoo_decode_f32_to_f64(
    const float* src,
    double* dst,
    size_t n,
    bool use_nt) {
    if (n < 65536 || g_pool.nthreads <= 1) {
        osoo_decode_f32_to_f64_serial(src, dst, n, use_nt);
        return;
    }
    struct Ctx {
        const float* src;
        double* dst;
        size_t n;
        bool use_nt;
    } ctx{src, dst, n, use_nt};

    auto fn = [](void* p, int tid, int nt) {
        auto* c = static_cast<Ctx*>(p);
        const size_t total_g64 = c->n >> 6;
        const size_t beg = ((total_g64 * tid) / nt) << 6;
        const size_t end = (tid + 1 == nt) ? c->n : (((total_g64 * (tid + 1)) / nt) << 6);
        if (beg < end) {
            osoo_decode_f32_to_f64_serial(c->src + beg, c->dst + beg, end - beg, c->use_nt);
        }
    };
    run_parallel(fn, &ctx, g_pool.nthreads);
}

void osoo_stream_copy(void* dst, const void* src, size_t bytes, bool use_nt) {
    if (bytes < 262144 || g_pool.nthreads <= 1) {
        stream_copy_range(static_cast<char*>(dst), static_cast<const char*>(src), bytes, use_nt);
        return;
    }
    struct Ctx {
        char* dst;
        const char* src;
        size_t bytes;
        bool use_nt;
    } ctx{static_cast<char*>(dst), static_cast<const char*>(src), bytes, use_nt};

    auto fn = [](void* p, int tid, int nt) {
        auto* c = static_cast<Ctx*>(p);
        const size_t blocks = c->bytes >> 9;  // 512B aligned slices
        const size_t beg = ((blocks * tid) / nt) << 9;
        const size_t end = (tid + 1 == nt) ? c->bytes : (((blocks * (tid + 1)) / nt) << 9);
        if (beg < end) {
            stream_copy_range(c->dst + beg, c->src + beg, end - beg, c->use_nt);
        }
    };
    run_parallel(fn, &ctx, g_pool.nthreads);
}

void osoo_scatter_add_cpu(
    double* grid,
    const double* energy,
    const int64_t* coords,
    int N,
    int W) {
    const int64_t W64 = static_cast<int64_t>(W);
    for (int i = 0; i < N; ++i) {
        const int64_t r = coords[2 * static_cast<size_t>(i)];
        const int64_t c = coords[2 * static_cast<size_t>(i) + 1];
        grid[r * W64 + c] += energy[i];
    }
}
