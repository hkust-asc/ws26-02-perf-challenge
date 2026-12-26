#include "legacyflow.h"
#include "codec20.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <mutex>
#include <omp.h>
#include <sched.h>
#include <thread>
#include <vector>

namespace {

static constexpr double INT24_MAX_D = 8388607.0;
static constexpr double INT24_RANGE_D = 2.0;
static constexpr double INT24_Q_SCALE = INT24_MAX_D / INT24_RANGE_D;
static constexpr double INT30_SCALE = 1073741824.0;  // 2^30
static constexpr int MAX_POOL_THREADS = 4;

static int get_codec_threads() {
    static int cached = 0;
    if (cached == 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        int cnt = 0;
        if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
            cnt = CPU_COUNT(&mask);
        }
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (cnt <= 0) cnt = (hw > 0) ? hw : 1;
        if (const char* env_cpus = std::getenv("SLURM_CPUS_PER_TASK")) {
            int s = std::atoi(env_cpus);
            if (s > 0) cnt = std::min(cnt, s);
        }
        // Default: 2 threads per codec call (gives ~85-95% of peak BW on Zen 1
        // and leaves cores free when d2h_worker overlaps main H2D thread).
        cached = std::max(1, std::min(cnt, 2));
        if (const char* env_nt = std::getenv("LF_HW_THREADS")) {
            int s = std::atoi(env_nt);
            if (s > 0) cached = std::min(s, MAX_POOL_THREADS);
        }
    }
    return cached;
}

// Lightweight persistent spin-then-sleep thread pool.
// Sub-microsecond dispatch latency when active; sleeps on cv when idle.
// Uses try_lock so if two host threads (e.g. main H2D + d2h_worker) invoke
// codecs concurrently, the second executes directly without blocking.
struct CodecPool {
    using Fn = void (*)(void*, int, int);

    int n_workers = 0;
    std::vector<std::thread> threads;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> done_cnt{0};
    std::atomic<bool> stop{false};
    std::atomic<int> sleepers{0};
    std::mutex cv_mtx;
    std::condition_variable cv;
    std::mutex run_mtx;
    Fn cur_fn = nullptr;
    void* cur_ctx = nullptr;
    int cur_nt = 1;

    CodecPool() {
        int max_t = get_codec_threads();
        n_workers = std::max(0, std::min(max_t, MAX_POOL_THREADS) - 1);
        threads.reserve(static_cast<size_t>(n_workers));
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back([this, w]() { worker_loop(w + 1); });
        }
    }

    ~CodecPool() {
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(cv_mtx);
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            uint64_t g = gen.load(std::memory_order_acquire);
            if (g == seen) {
                bool woke = false;
                for (int s = 0; s < 400; ++s) {
                    _mm_pause();
                    g = gen.load(std::memory_order_acquire);
                    if (g != seen) {
                        woke = true;
                        break;
                    }
                }
                if (!woke) {
                    sleepers.fetch_add(1, std::memory_order_acq_rel);
                    std::unique_lock<std::mutex> lk(cv_mtx);
                    cv.wait(lk, [&]() {
                        return gen.load(std::memory_order_acquire) != seen ||
                               stop.load(std::memory_order_acquire);
                    });
                    sleepers.fetch_sub(1, std::memory_order_acq_rel);
                    g = gen.load(std::memory_order_acquire);
                }
            }
            if (stop.load(std::memory_order_acquire)) return;
            seen = g;
            if (tid < cur_nt) {
                cur_fn(cur_ctx, tid, cur_nt);
                done_cnt.fetch_add(1, std::memory_order_release);
            }
        }
    }

    void run(int nt, Fn fn, void* ctx) {
        if (nt <= 1 || n_workers == 0) {
            fn(ctx, 0, 1);
            return;
        }
        std::unique_lock<std::mutex> rlk(run_mtx, std::try_to_lock);
        if (!rlk.owns_lock()) {
            fn(ctx, 0, 1);
            return;
        }
        nt = std::min(nt, n_workers + 1);
        cur_fn = fn;
        cur_ctx = ctx;
        cur_nt = nt;
        done_cnt.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        if (sleepers.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(cv_mtx);
            cv.notify_all();
        }
        fn(ctx, 0, nt);
        const int need = nt - 1;
        while (done_cnt.load(std::memory_order_acquire) < need) {
            _mm_pause();
        }
    }
};

static CodecPool& get_pool() {
    static CodecPool pool;
    return pool;
}

static inline int32_t clamp_i24(int32_t q) {
    if (q > 8388607) return 8388607;
    if (q < -8388607) return -8388607;
    return q;
}

static inline void store_i24_scalar(uint8_t* p, int32_t q) {
    uint32_t u = static_cast<uint32_t>(clamp_i24(q));
    p[0] = static_cast<uint8_t>(u & 0xFFu);
    p[1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((u >> 16) & 0xFFu);
}

static void f64_to_f32_scan_range(
    const double* src,
    float* dst,
    size_t i_begin,
    size_t i_end,
    bool nt_store,
    double* out_max,
    int* out_fin) {
    const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    const __m256d vinf = _mm256_set1_pd(INFINITY);
    __m256d vmax = _mm256_setzero_pd();
    __m256d vbad = _mm256_setzero_pd();

    for (size_t i = i_begin; i < i_end; i += 8) {
        __m256d d0 = _mm256_loadu_pd(src + i);
        __m256d d1 = _mm256_loadu_pd(src + i + 4);
        __m256d a0 = _mm256_and_pd(d0, abs_mask);
        __m256d a1 = _mm256_and_pd(d1, abs_mask);
        vbad = _mm256_or_pd(vbad, _mm256_cmp_pd(a0, vinf, _CMP_NLT_UQ));
        vbad = _mm256_or_pd(vbad, _mm256_cmp_pd(a1, vinf, _CMP_NLT_UQ));
        vmax = _mm256_max_pd(vmax, _mm256_max_pd(a0, a1));

        __m128 f0 = _mm256_cvtpd_ps(d0);
        __m128 f1 = _mm256_cvtpd_ps(d1);
        __m256 f01 = _mm256_insertf128_ps(_mm256_castps128_ps256(f0), f1, 1);
        if (nt_store) {
            _mm256_stream_ps(dst + i, f01);
        } else {
            _mm256_storeu_ps(dst + i, f01);
        }
    }
    if (nt_store) _mm_sfence();
    *out_fin = (_mm256_movemask_pd(vbad) == 0) ? 1 : 0;
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, vmax);
    *out_max = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
}

static void f64_to_int24_scan_range(
    const double* src,
    uint8_t* dst3,
    size_t g_begin,
    size_t g_end,
    bool nt_store,
    double* out_max,
    int* out_fin) {
    const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    const __m256d vinf = _mm256_set1_pd(INFINITY);
    const __m256d vqscale = _mm256_set1_pd(INT24_Q_SCALE);
    const __m128i pack_mask = _mm_setr_epi8(
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);

    __m256d vmax = _mm256_setzero_pd();
    __m256d vbad = _mm256_setzero_pd();

    for (size_t g = g_begin; g < g_end; ++g) {
        const size_t i = g << 4;
        __m128i s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            __m256d d0 = _mm256_loadu_pd(src + i + 4 * k);
            __m256d a0 = _mm256_and_pd(d0, abs_mask);
            vbad = _mm256_or_pd(vbad, _mm256_cmp_pd(a0, vinf, _CMP_NLT_UQ));
            vmax = _mm256_max_pd(vmax, a0);
            __m128i q = _mm256_cvtpd_epi32(_mm256_mul_pd(d0, vqscale));
            s[k] = _mm_shuffle_epi8(q, pack_mask);
        }
        __m128i o0 = _mm_or_si128(s[0], _mm_slli_si128(s[1], 12));
        __m128i o1 = _mm_or_si128(_mm_srli_si128(s[1], 4), _mm_slli_si128(s[2], 8));
        __m128i o2 = _mm_or_si128(_mm_srli_si128(s[2], 8), _mm_slli_si128(s[3], 4));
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
    *out_fin = (_mm256_movemask_pd(vbad) == 0) ? 1 : 0;
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, vmax);
    *out_max = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
}

static void c20_to_f64_range(
    const uint32_t* src_w,
    double* dst,
    size_t g_begin,
    size_t g_end,
    bool nt_store) {
    const __m256 vscale = _mm256_set1_ps(lf20::SCALE_DEC_F);
    const __m256 v05 = _mm256_set1_ps(0.5f);
    const __m256 v01f = _mm256_set1_ps(0.1f);
    const __m256i vb0 = _mm256_set1_epi32(static_cast<int>(lf20::B0));
    const __m256i v8 = _mm256_set1_epi32(8);
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i vmaskf = _mm256_set1_epi32(0xF);
    const __m256i vmask7 = _mm256_set1_epi32(7);

    for (size_t g = g_begin; g < g_end; ++g) {
        const uint32_t* gp = src_w + g * lf20::WORDS_PER_GROUP;
        const uint32_t hi = gp[0];
        const __m256i lowv = _mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 1)));
        const __m256i vhi = _mm256_set1_epi32(static_cast<int>(hi));
        const __m256i h = _mm256_and_si256(_mm256_srlv_epi32(vhi, shifts), vmaskf);
        const __m256i mag = _mm256_or_si256(
            lowv, _mm256_slli_epi32(_mm256_and_si256(h, vmask7), 16));
        const __m256 magf = _mm256_cvtepi32_ps(mag);
        const __m256 prod = _mm256_fmadd_ps(magf, vscale, v05);
        const __m256i delta = _mm256_cvttps_epi32(prod);
        __m256 xm = _mm256_sub_ps(
            _mm256_castsi256_ps(_mm256_add_epi32(delta, vb0)), v01f);
        const __m256i signm = _mm256_slli_epi32(_mm256_and_si256(h, v8), 28);
        xm = _mm256_xor_ps(xm, _mm256_castsi256_ps(signm));
        const __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(xm));
        const __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(xm, 1));
        const size_t base = g << 3;
        if (nt_store) {
            _mm256_stream_pd(dst + base, d0);
            _mm256_stream_pd(dst + base + 4, d1);
        } else {
            _mm256_storeu_pd(dst + base, d0);
            _mm256_storeu_pd(dst + base + 4, d1);
        }
    }
    if (nt_store) _mm_sfence();
}

}  // namespace

void host_f64_to_f32_scan(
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

    const size_t n8 = n >> 3;
    const size_t vec_end = n8 << 3;
    const bool nt_store = (n > 131072) && ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0);
    const int nt = (n >= 32768) ? get_codec_threads() : 1;

    double global_max = 0.0;
    int global_finite = 1;

    if (n8 > 0) {
        if (nt <= 1) {
            f64_to_f32_scan_range(src, dst, 0, vec_end, nt_store, &global_max, &global_finite);
        } else {
            struct Ctx {
                const double* s;
                float* d;
                size_t n8;
                bool nt_st;
                double mx[MAX_POOL_THREADS];
                int fn[MAX_POOL_THREADS];
                int used_nt;
            };
            Ctx ctx{src, dst, n8, nt_store, {}, {}, 1};
            for (int t = 0; t < MAX_POOL_THREADS; ++t) { ctx.mx[t] = 0.0; ctx.fn[t] = 1; }
            get_pool().run(nt, [](void* p, int tid, int nthr) {
                auto* c = static_cast<Ctx*>(p);
                if (tid == 0) c->used_nt = nthr;
                size_t g0 = (c->n8 * static_cast<size_t>(tid)) / static_cast<size_t>(nthr);
                size_t g1 = (c->n8 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthr);
                f64_to_f32_scan_range(c->s, c->d, g0 << 3, g1 << 3, c->nt_st, &c->mx[tid], &c->fn[tid]);
            }, &ctx);
            for (int t = 0; t < ctx.used_nt; ++t) {
                global_max = std::max(global_max, ctx.mx[t]);
                global_finite &= ctx.fn[t];
            }
        }
    }

    for (size_t i = vec_end; i < n; ++i) {
        double v = src[i];
        if (!std::isfinite(v)) {
            global_finite = 0;
        } else {
            global_max = std::max(global_max, std::fabs(v));
        }
        dst[i] = static_cast<float>(v);
    }

    *out_max_abs = global_max;
    *out_all_finite = global_finite;
}

void host_f32_to_f64(const float* src, double* dst, size_t n, bool use_nt) {
    if (n == 0) return;
    const bool nt_store = use_nt && (n >= 65536);
    uintptr_t daddr = reinterpret_cast<uintptr_t>(dst);
    const size_t mis = static_cast<size_t>(daddr & 31u);
    const size_t prefix = nt_store ? (mis ? std::min(n, (32 - mis) / sizeof(double)) : 0) : 0;
    const size_t rem = n - prefix;
    const size_t n8 = rem >> 3;
    const size_t vec_end = prefix + (n8 << 3);

    for (size_t i = 0; i < prefix; ++i) dst[i] = static_cast<double>(src[i]);

    if (n8 > 0) {
        const int nt = (n >= 32768) ? get_codec_threads() : 1;
        struct Ctx {
            const float* s;
            double* d;
            size_t prefix;
            size_t n8;
            bool nt_st;
        };
        Ctx ctx{src, dst, prefix, n8, nt_store};
        get_pool().run(nt, [](void* p, int tid, int nthr) {
            auto* c = static_cast<Ctx*>(p);
            size_t g0 = (c->n8 * static_cast<size_t>(tid)) / static_cast<size_t>(nthr);
            size_t g1 = (c->n8 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthr);
            size_t i0 = c->prefix + (g0 << 3);
            size_t i1 = c->prefix + (g1 << 3);
            for (size_t i = i0; i < i1; i += 8) {
                __m128 f0 = _mm_loadu_ps(c->s + i);
                __m128 f1 = _mm_loadu_ps(c->s + i + 4);
                __m256d d0 = _mm256_cvtps_pd(f0);
                __m256d d1 = _mm256_cvtps_pd(f1);
                if (c->nt_st) {
                    _mm256_stream_pd(c->d + i, d0);
                    _mm256_stream_pd(c->d + i + 4, d1);
                } else {
                    _mm256_storeu_pd(c->d + i, d0);
                    _mm256_storeu_pd(c->d + i + 4, d1);
                }
            }
            if (c->nt_st) _mm_sfence();
        }, &ctx);
    }

    for (size_t i = vec_end; i < n; ++i) {
        dst[i] = static_cast<double>(src[i]);
    }
}

void host_f64_to_int24_scan(
    const double* src,
    uint8_t* dst3,
    size_t n,
    double* out_max_abs,
    int* out_all_finite) {
    if (n == 0) {
        *out_max_abs = 0.0;
        *out_all_finite = 1;
        return;
    }

    const size_t n16 = n >> 4;
    static const int i24_nt_mode = []() {
        if (const char* e = std::getenv("LF_I24_NT")) {
            int v = std::atoi(e);
            if (v == 0 || v == 1 || v == 2) return v;
        }
        return 2;  // auto: temporal when L2-resident (<= 384 KiB), NT when larger
    }();
    const bool want_nt = (i24_nt_mode == 1) || (i24_nt_mode == 2 && n > 131072);
    const bool nt_store = want_nt && ((reinterpret_cast<uintptr_t>(dst3) & 15u) == 0);
    const int nt = (n >= 131072) ? get_codec_threads() : 1;

    double global_max = 0.0;
    int global_finite = 1;

    if (n16 > 0) {
        if (nt <= 1) {
            f64_to_int24_scan_range(src, dst3, 0, n16, nt_store, &global_max, &global_finite);
        } else {
            struct Ctx {
                const double* s;
                uint8_t* d;
                size_t n16;
                bool nt_st;
                double mx[MAX_POOL_THREADS];
                int fn[MAX_POOL_THREADS];
                int used_nt;
            };
            Ctx ctx{src, dst3, n16, nt_store, {}, {}, 1};
            for (int t = 0; t < MAX_POOL_THREADS; ++t) { ctx.mx[t] = 0.0; ctx.fn[t] = 1; }
            get_pool().run(nt, [](void* p, int tid, int nthr) {
                auto* c = static_cast<Ctx*>(p);
                if (tid == 0) c->used_nt = nthr;
                size_t g0 = (c->n16 * static_cast<size_t>(tid)) / static_cast<size_t>(nthr);
                size_t g1 = (c->n16 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthr);
                f64_to_int24_scan_range(c->s, c->d, g0, g1, c->nt_st, &c->mx[tid], &c->fn[tid]);
            }, &ctx);
            for (int t = 0; t < ctx.used_nt; ++t) {
                global_max = std::max(global_max, ctx.mx[t]);
                global_finite &= ctx.fn[t];
            }
        }
    }

    // Remaining elements (<16)
    const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    const __m256d vinf = _mm256_set1_pd(INFINITY);
    const __m256d vqscale = _mm256_set1_pd(INT24_Q_SCALE);
    const __m128i vmin_q = _mm_set1_epi32(-8388607);
    const __m128i vmax_q = _mm_set1_epi32(8388607);
    const __m128i pack_mask = _mm_setr_epi8(
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);

    size_t i = n16 << 4;
    for (; i + 4 <= n; i += 4) {
        __m256d d0 = _mm256_loadu_pd(src + i);
        __m256d a0 = _mm256_and_pd(d0, abs_mask);
        if (_mm256_movemask_pd(_mm256_cmp_pd(a0, vinf, _CMP_NLT_UQ)) != 0) {
            global_finite = 0;
        }
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, a0);
        global_max = std::max(global_max,
                              std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3])));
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
            global_finite = 0;
            store_i24_scalar(dst3 + i * 3, 0);
        } else {
            global_max = std::max(global_max, std::fabs(v));
            int32_t q = static_cast<int32_t>(std::rint(v * INT24_Q_SCALE));
            store_i24_scalar(dst3 + i * 3, q);
        }
    }

    *out_max_abs = global_max;
    *out_all_finite = global_finite;
}

void host_c20_to_f64(const uint8_t* src_buf, double* dst, size_t n, bool use_nt) {
    if (n == 0) return;
    const uint32_t* src_w = reinterpret_cast<const uint32_t*>(src_buf);
    const bool nt_store = use_nt && (n >= 65536) &&
                          ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0);
    const size_t nfull = n >> 3;
    const int nt = (n >= 131072) ? get_codec_threads() : 1;

    if (nfull > 0) {
        if (nt <= 1) {
            c20_to_f64_range(src_w, dst, 0, nfull, nt_store);
        } else {
            struct Ctx {
                const uint32_t* s;
                double* d;
                size_t nfull;
                bool nt_st;
            };
            Ctx ctx{src_w, dst, nfull, nt_store};
            get_pool().run(nt, [](void* p, int tid, int nthr) {
                auto* c = static_cast<Ctx*>(p);
                size_t g0 = (c->nfull * static_cast<size_t>(tid)) / static_cast<size_t>(nthr);
                size_t g1 = (c->nfull * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthr);
                c20_to_f64_range(c->s, c->d, g0, g1, c->nt_st);
            }, &ctx);
        }
    }

    for (size_t i = nfull << 3; i < n; ++i) {
        const size_t g = i >> 3;
        const int k = static_cast<int>(i & 7);
        const uint32_t* gp = src_w + g * lf20::WORDS_PER_GROUP;
        const uint32_t hi = gp[0];
        const uint32_t lo = gp[1 + (k >> 1)];
        const uint32_t h = (hi >> (4 * k)) & 0xFu;
        const uint32_t sgn = h >> 3;
        const uint32_t lo16 = (lo >> ((k & 1) * 16)) & 0xFFFFu;
        const uint32_t mag = lo16 | ((h & 0x7u) << 16);
        const uint32_t delta = static_cast<uint32_t>(static_cast<float>(mag) * lf20::SCALE_DEC_F + 0.5f);
        const uint32_t ub = lf20::B0 + delta;
        float zf;
        std::memcpy(&zf, &ub, sizeof(zf));
        double x = static_cast<double>(zf - 0.1f);
        if (sgn) x = -x;
        dst[i] = x;
    }
}

void host_pack_p_i32_scan(
    const double* P,
    int32_t* dst_q,
    double* dst_scale,
    int rows,
    int D,
    double* out_max_abs,
    int* out_all_finite) {
    if (rows <= 0 || D <= 0) {
        *out_max_abs = 0.0;
        *out_all_finite = 1;
        return;
    }

    const __m256i abs_mask = _mm256_set1_epi64x(0x7fffffffffffffffLL);
    const __m256i exp_mask = _mm256_set1_epi64x(0x7ff0000000000000LL);
    const int d_vec_end = D & ~3;

    double global_max = 0.0;
    int global_finite = 1;

    for (int r = 0; r < rows; ++r) {
        const double* src = P + static_cast<size_t>(r) * D;
        int32_t* dst = dst_q + static_cast<size_t>(r) * D;

        __m256d vmax = _mm256_setzero_pd();
        __m256i vbad = _mm256_setzero_si256();
        for (int d = 0; d < d_vec_end; d += 4) {
            __m256d dv = _mm256_loadu_pd(src + d);
            __m256i iv = _mm256_castpd_si256(dv);
            vbad = _mm256_or_si256(vbad, _mm256_cmpeq_epi64(_mm256_and_si256(iv, exp_mask), exp_mask));
            vmax = _mm256_max_pd(vmax, _mm256_castsi256_pd(_mm256_and_si256(iv, abs_mask)));
        }
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, vmax);
        double rmax = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
        int rfin = (_mm256_movemask_pd(_mm256_castsi256_pd(vbad)) == 0) ? 1 : 0;
        for (int d = d_vec_end; d < D; ++d) {
            double v = src[d];
            if (!std::isfinite(v)) {
                rfin = 0;
            } else {
                rmax = std::max(rmax, std::fabs(v));
            }
        }

        if (!rfin) {
            global_finite = 0;
            dst_scale[r] = 0.0;
            continue;
        }
        global_max = std::max(global_max, rmax);
        if (rmax == 0.0) {
            dst_scale[r] = 0.0;
            std::memset(dst, 0, static_cast<size_t>(D) * sizeof(int32_t));
            continue;
        }
        double inv = INT30_SCALE / rmax;
        dst_scale[r] = rmax * (1.0 / INT30_SCALE);
        __m256d vinv = _mm256_set1_pd(inv);
        for (int d = 0; d < d_vec_end; d += 4) {
            __m256d dv = _mm256_loadu_pd(src + d);
            __m128i qi = _mm256_cvtpd_epi32(_mm256_mul_pd(dv, vinv));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d), qi);
        }
        for (int d = d_vec_end; d < D; ++d) {
            dst[d] = static_cast<int32_t>(std::rint(src[d] * inv));
        }
    }

    *out_max_abs = global_max;
    *out_all_finite = global_finite;
}


static constexpr double INT31_SCALE = 2147483520.0;

static void pack_p_i31_range(
    const double* P,
    int32_t* dst_q,
    double* dst_scale,
    int r_begin,
    int r_end,
    int D,
    double* out_max_abs,
    double* out_max_rnorm2,
    double* out_max_ep2,
    int* out_all_finite) {
    const __m256d abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    const __m256d vinf = _mm256_set1_pd(INFINITY);
    const int d_vec = D & ~3;

    double gmax = 0.0;
    double grnorm2 = 0.0;
    double gep2 = 0.0;
    int gfin = 1;

    for (int r = r_begin; r < r_end; ++r) {
        const double* src = P + static_cast<size_t>(r) * D;
        int32_t* dst = dst_q + static_cast<size_t>(r) * D;

        __m256d vmax = _mm256_setzero_pd();
        __m256d vbad = _mm256_setzero_pd();
        __m256d vn2 = _mm256_setzero_pd();
        for (int d = 0; d < d_vec; d += 4) {
            __m256d dv = _mm256_loadu_pd(src + d);
            __m256d av = _mm256_and_pd(dv, abs_mask);
            vbad = _mm256_or_pd(vbad, _mm256_cmp_pd(av, vinf, _CMP_NLT_UQ));
            vmax = _mm256_max_pd(vmax, av);
            vn2 = _mm256_fmadd_pd(dv, dv, vn2);
        }
        alignas(32) double tmp[4], tn[4];
        _mm256_store_pd(tmp, vmax);
        _mm256_store_pd(tn, vn2);
        double rmax = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
        double rn2 = (tn[0] + tn[1]) + (tn[2] + tn[3]);
        int rfin = (_mm256_movemask_pd(vbad) == 0) ? 1 : 0;
        for (int d = d_vec; d < D; ++d) {
            double v = src[d];
            if (!std::isfinite(v)) {
                rfin = 0;
            } else {
                rmax = std::max(rmax, std::fabs(v));
                rn2 += v * v;
            }
        }
        if (!rfin) {
            gfin = 0;
            dst_scale[r] = 0.0;
            break;
        }
        gmax = std::max(gmax, rmax);
        if (rmax > 16.0) {
            dst_scale[r] = 0.0;
            break;
        }
        grnorm2 = std::max(grnorm2, rn2);
        if (rmax == 0.0) {
            dst_scale[r] = 0.0;
            std::memset(dst, 0, static_cast<size_t>(D) * sizeof(int32_t));
            continue;
        }
        const double scale = rmax * (1.0 / INT31_SCALE);
        const double inv = INT31_SCALE / rmax;
        dst_scale[r] = scale;
        __m256d vinv = _mm256_set1_pd(inv);
        __m256d vsc = _mm256_set1_pd(scale);
        __m256d ve2 = _mm256_setzero_pd();
        for (int d = 0; d < d_vec; d += 4) {
            __m256d dv = _mm256_loadu_pd(src + d);
            __m128i qi = _mm256_cvtpd_epi32(_mm256_mul_pd(dv, vinv));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d), qi);
            __m256d rec = _mm256_mul_pd(_mm256_cvtepi32_pd(qi), vsc);
            __m256d err = _mm256_sub_pd(dv, rec);
            ve2 = _mm256_fmadd_pd(err, err, ve2);
        }
        alignas(32) double te[4];
        _mm256_store_pd(te, ve2);
        double ep2 = (te[0] + te[1]) + (te[2] + te[3]);
        for (int d = d_vec; d < D; ++d) {
            int32_t q = static_cast<int32_t>(std::rint(src[d] * inv));
            dst[d] = q;
            double e = src[d] - static_cast<double>(q) * scale;
            ep2 += e * e;
        }
        gep2 = std::max(gep2, ep2);
    }

    *out_max_abs = gmax;
    *out_max_rnorm2 = grnorm2;
    *out_max_ep2 = gep2;
    *out_all_finite = gfin;
}

void host_pack_p_i31_scan(
    const double* P,
    int32_t* dst_q,
    double* dst_scale,
    int rows,
    int D,
    double* out_max_abs,
    double* out_max_rnorm,
    double* out_max_ep,
    int* out_all_finite) {
    if (rows <= 0 || D <= 0) {
        *out_max_abs = 0.0;
        *out_max_rnorm = 0.0;
        *out_max_ep = 0.0;
        *out_all_finite = 1;
        return;
    }
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(D);
    const int nt = (total >= 32768) ? get_codec_threads() : 1;
    double gmax = 0.0, grn2 = 0.0, gep2 = 0.0;
    int gfin = 1;
    if (nt <= 1) {
        pack_p_i31_range(P, dst_q, dst_scale, 0, rows, D, &gmax, &grn2, &gep2, &gfin);
    } else {
        struct Ctx {
            const double* P;
            int32_t* q;
            double* sc;
            int rows;
            int D;
            double mx[MAX_POOL_THREADS];
            double rn2[MAX_POOL_THREADS];
            double ep2[MAX_POOL_THREADS];
            int fn[MAX_POOL_THREADS];
            int used_nt;
        };
        Ctx ctx{P, dst_q, dst_scale, rows, D, {}, {}, {}, {}, 1};
        for (int t = 0; t < MAX_POOL_THREADS; ++t) {
            ctx.mx[t] = 0.0; ctx.rn2[t] = 0.0; ctx.ep2[t] = 0.0; ctx.fn[t] = 1;
        }
        get_pool().run(nt, [](void* p, int tid, int nthr) {
            auto* c = static_cast<Ctx*>(p);
            if (tid == 0) c->used_nt = nthr;
            int r0 = (c->rows * tid) / nthr;
            int r1 = (c->rows * (tid + 1)) / nthr;
            pack_p_i31_range(c->P, c->q, c->sc, r0, r1, c->D,
                             &c->mx[tid], &c->rn2[tid], &c->ep2[tid], &c->fn[tid]);
        }, &ctx);
        for (int t = 0; t < ctx.used_nt; ++t) {
            gmax = std::max(gmax, ctx.mx[t]);
            grn2 = std::max(grn2, ctx.rn2[t]);
            gep2 = std::max(gep2, ctx.ep2[t]);
            gfin &= ctx.fn[t];
        }
    }
    *out_max_abs = gmax;
    *out_max_rnorm = std::sqrt(grn2);
    *out_max_ep = std::sqrt(gep2);
    *out_all_finite = gfin;
}

double host_m_norm_fast_ub(const double* M, int D) {
    if (D <= 0) return 0.0;
    double frob2 = 0.0;
    double max_row = 0.0;
    std::vector<double> col_sum(static_cast<size_t>(D), 0.0);
    for (int i = 0; i < D; ++i) {
        const double* row = M + static_cast<size_t>(i) * D;
        double rs = 0.0;
        for (int j = 0; j < D; ++j) {
            double v = row[j];
            if (!std::isfinite(v)) return INFINITY;
            double av = std::fabs(v);
            frob2 += v * v;
            rs += av;
            col_sum[static_cast<size_t>(j)] += av;
        }
        max_row = std::max(max_row, rs);
    }
    double max_col = 0.0;
    for (int j = 0; j < D; ++j) max_col = std::max(max_col, col_sum[static_cast<size_t>(j)]);
    return std::min(std::sqrt(frob2), std::sqrt(max_row * max_col));
}

static void gram_square_mt(const double* A, double* C, int D) {
    // C = A^T A (symmetric), rows partitioned across SpinPool threads
    const int nt = (D >= 96) ? get_codec_threads() : 1;
    struct Ctx { const double* A; double* C; int D; };
    Ctx ctx{A, C, D};
    get_pool().run(nt, [](void* p, int tid, int nthr) {
        auto* c = static_cast<Ctx*>(p);
        const int D = c->D;
        const int i0 = (D * tid) / nthr;
        const int i1 = (D * (tid + 1)) / nthr;
        for (int k = 0; k < D; ++k) {
            const double* ak = c->A + static_cast<size_t>(k) * D;
            for (int i = i0; i < i1; ++i) {
                const double aki = ak[i];
                double* ci = c->C + static_cast<size_t>(i) * D;
                __m256d va = _mm256_set1_pd(aki);
                int j = 0;
                for (; j + 4 <= D; j += 4) {
                    __m256d g = _mm256_loadu_pd(ci + j);
                    __m256d b = _mm256_loadu_pd(ak + j);
                    _mm256_storeu_pd(ci + j, _mm256_fmadd_pd(va, b, g));
                }
                for (; j < D; ++j) ci[j] += aki * ak[j];
            }
        }
    }, &ctx);
}

double host_m_norm_gram_ub(const double* M, int D, bool use_g2) {
    if (D <= 0) return 0.0;
    if (D > 256) return host_m_norm_fast_ub(M, D);
    for (int i = 0; i < D * D; ++i) {
        if (!std::isfinite(M[i])) return INFINITY;
    }
    std::vector<double> G(static_cast<size_t>(D) * D, 0.0);
    gram_square_mt(M, G.data(), D);
    double max_col = 0.0;
    for (int i = 0; i < D; ++i) {
        double s = 0.0;
        const double* gi = G.data() + static_cast<size_t>(i) * D;
        for (int j = 0; j < D; ++j) s += std::fabs(gi[j]);
        max_col = std::max(max_col, s);
    }
    double ub1 = std::sqrt(max_col);
    if (use_g2 && D <= 128) {
        std::vector<double> G2(static_cast<size_t>(D) * D, 0.0);
        gram_square_mt(G.data(), G2.data(), D);
        double max_col2 = 0.0;
        for (int i = 0; i < D; ++i) {
            double s = 0.0;
            const double* g2i = G2.data() + static_cast<size_t>(i) * D;
            for (int j = 0; j < D; ++j) s += std::fabs(g2i[j]);
            max_col2 = std::max(max_col2, s);
        }
        double ub2 = std::pow(max_col2, 0.25);
        return std::min(ub1, ub2);
    }
    return ub1;
}

void host_prefault_omp(double* dst, size_t n) {
    if (n == 0) return;
    const size_t stride = 512;
    const size_t npages = (n + stride - 1) / stride;
    for (size_t p = 0; p < npages; ++p) {
        dst[p * stride] = 0.0;
    }
}

void host_memcpy_omp(void* dst, const void* src, size_t bytes) {
    if (bytes < 524288) {
        std::memcpy(dst, src, bytes);
        return;
    }
    const int nt = get_codec_threads();
    if (nt <= 1) {
        std::memcpy(dst, src, bytes);
        return;
    }
    struct Ctx { char* d; const char* s; size_t bytes; };
    Ctx ctx{static_cast<char*>(dst), static_cast<const char*>(src), bytes};
    get_pool().run(nt, [](void* p, int tid, int nthr) {
        auto* c = static_cast<Ctx*>(p);
        size_t o0 = ((c->bytes * static_cast<size_t>(tid)) / static_cast<size_t>(nthr)) & ~63ULL;
        size_t o1 = (tid + 1 == nthr)
                        ? c->bytes
                        : (((c->bytes * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nthr)) & ~63ULL);
        if (o1 > o0) std::memcpy(c->d + o0, c->s + o0, o1 - o0);
    }, &ctx);
}

void host_stream_copy(void* dst, const void* src, size_t bytes, int mode) {
    if (mode <= 0 || bytes < 262144) {
        host_memcpy_omp(dst, src, bytes);
        return;
    }
    char* d0 = static_cast<char*>(dst);
    const char* s0 = static_cast<const char*>(src);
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

void host_scatter_add_cpu(
    double* grid,
    const double* energy,
    const int64_t* coords,
    int N,
    int W) {
    for (int i = 0; i < N; ++i) {
        int64_t r = coords[2 * i];
        int64_t c = coords[2 * i + 1];
        grid[r * static_cast<int64_t>(W) + c] += energy[i];
    }
}
