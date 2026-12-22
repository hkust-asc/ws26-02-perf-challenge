#include <immintrin.h>
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

static int cast_threads = 1;

extern "C" void lf_set_cast_threads(int threads) {
    cast_threads = std::max(1, std::min(4, threads));
}

static inline __m256 cvt8_pd_ps(const double* source) {
    const __m128 low = _mm256_cvtpd_ps(_mm256_loadu_pd(source));
    const __m128 high = _mm256_cvtpd_ps(_mm256_loadu_pd(source + 4));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(low), high, 1);
}

static void stream_d2f_range(const double* input, float* output, long cells) {
    long index = 0;
    while (index < cells && (reinterpret_cast<uintptr_t>(output + index) & 31u)) {
        output[index] = static_cast<float>(input[index]);
        ++index;
    }
    for (; index + 15 < cells; index += 16) {
        _mm256_stream_ps(output + index, cvt8_pd_ps(input + index));
        _mm256_stream_ps(output + index + 8, cvt8_pd_ps(input + index + 8));
    }
    for (; index + 7 < cells; index += 8) {
        _mm256_stream_ps(output + index, cvt8_pd_ps(input + index));
    }
    for (; index + 3 < cells; index += 4) {
        _mm_stream_ps(output + index, _mm256_cvtpd_ps(_mm256_loadu_pd(input + index)));
    }
    for (; index < cells; ++index) {
        output[index] = static_cast<float>(input[index]);
    }
    _mm_sfence();
}

extern "C" void lf_stream_d2f(const double* input, float* output, long cells) {
    const int threads = cast_threads;
    if (threads <= 1 || cells < 65536) {
        stream_d2f_range(input, output, cells);
        return;
    }
    #pragma omp parallel num_threads(threads)
    {
        const long count = omp_get_num_threads();
        const long rank = omp_get_thread_num();
        long begin = ((cells * rank) / count + 7) & ~7L;
        long end = ((cells * (rank + 1)) / count + 7) & ~7L;
        if (rank == 0) begin = 0;
        if (rank + 1 == count) end = cells;
        if (end > cells) end = cells;
        if (begin < end) {
            stream_d2f_range(input + begin, output + begin, end - begin);
        }
    }
}

extern "C" void lf_stream_d2f_rows(const double* input, float* output, int rows, int width,
                                   int stride) {
    for (int row = 0; row < rows; ++row) {
        const double* source = input + static_cast<long>(row) * width;
        float* destination = output + static_cast<long>(row) * stride;
        int column = 0;
        if ((reinterpret_cast<uintptr_t>(destination) & 31u) == 0) {
            for (; column + 15 < width; column += 16) {
                _mm256_stream_ps(destination + column, cvt8_pd_ps(source + column));
                _mm256_stream_ps(destination + column + 8, cvt8_pd_ps(source + column + 8));
            }
            for (; column + 7 < width; column += 8) {
                _mm256_stream_ps(destination + column, cvt8_pd_ps(source + column));
            }
        }
        while (column < width
               && (reinterpret_cast<uintptr_t>(destination + column) & 15u)) {
            destination[column] = static_cast<float>(source[column]);
            ++column;
        }
        for (; column + 7 < width; column += 8) {
            _mm_stream_ps(destination + column,
                          _mm256_cvtpd_ps(_mm256_loadu_pd(source + column)));
            _mm_stream_ps(destination + column + 4,
                          _mm256_cvtpd_ps(_mm256_loadu_pd(source + column + 4)));
        }
        for (; column + 3 < width; column += 4) {
            _mm_stream_ps(destination + column,
                          _mm256_cvtpd_ps(_mm256_loadu_pd(source + column)));
        }
        for (; column < width; ++column) {
            destination[column] = static_cast<float>(source[column]);
        }
    }
    _mm_sfence();
}

extern "C" void lf_stream_f2d_rows(const float* input, double* output, int rows, int width,
                                   int stride) {
    for (int row = 0; row < rows; ++row) {
        const float* source = input + static_cast<long>(row) * stride;
        double* destination = output + static_cast<long>(row) * width;
        int column = 0;
        for (; column + 7 < width; column += 8) {
            const __m256 values = _mm256_loadu_ps(source + column);
            _mm256_storeu_pd(destination + column, _mm256_cvtps_pd(_mm256_castps256_ps128(values)));
            _mm256_storeu_pd(destination + column + 4,
                             _mm256_cvtps_pd(_mm256_extractf128_ps(values, 1)));
        }
        for (; column + 3 < width; column += 4) {
            _mm256_storeu_pd(destination + column,
                             _mm256_cvtps_pd(_mm_loadu_ps(source + column)));
        }
        for (; column < width; ++column) {
            destination[column] = static_cast<double>(source[column]);
        }
    }
}

template <bool Prefetch>
static inline void cast_d2f_avx2_range(const double* src, float* dst, long n) {
    long i = 0;
    for (; i + 15 < n; i += 16) {
        if (Prefetch) {
            _mm_prefetch(reinterpret_cast<const char*>(src + i + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(src + i + 72), _MM_HINT_T0);
        }
        __m256d a0 = _mm256_loadu_pd(src + i);
        __m256d a1 = _mm256_loadu_pd(src + i + 4);
        __m256d a2 = _mm256_loadu_pd(src + i + 8);
        __m256d a3 = _mm256_loadu_pd(src + i + 12);
        __m128 b0 = _mm256_cvtpd_ps(a0);
        __m128 b1 = _mm256_cvtpd_ps(a1);
        __m128 b2 = _mm256_cvtpd_ps(a2);
        __m128 b3 = _mm256_cvtpd_ps(a3);
        _mm256_storeu_ps(dst + i, _mm256_set_m128(b1, b0));
        _mm256_storeu_ps(dst + i + 8, _mm256_set_m128(b3, b2));
    }
    for (; i + 7 < n; i += 8) {
        __m128 b0 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i));
        __m128 b1 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i + 4));
        _mm256_storeu_ps(dst + i, _mm256_set_m128(b1, b0));
    }
    for (; i < n; ++i) dst[i] = static_cast<float>(src[i]);
}

template <bool Prefetch>
static inline void cast_d2f_avx2_rows_range(const double* src, float* dst,
                                            int r0, int r1, int width, int stride) {
    if (width == stride) {
        cast_d2f_avx2_range<Prefetch>(
            src + static_cast<long>(r0) * width,
            dst + static_cast<long>(r0) * width,
            static_cast<long>(r1 - r0) * width);
        return;
    }
    for (int r = r0; r < r1; ++r) {
        cast_d2f_avx2_range<Prefetch>(
            src + static_cast<long>(r) * width,
            dst + static_cast<long>(r) * stride,
            width);
    }
}

template <bool Prefetch>
static inline void cast_d2f_avx2_nt_range(const double* src, float* dst, long n) {
    long i = 0;
    while (i < n && (reinterpret_cast<uintptr_t>(dst + i) & 31u)) {
        dst[i] = static_cast<float>(src[i]);
        ++i;
    }
    for (; i + 15 < n; i += 16) {
        if (Prefetch) {
            _mm_prefetch(reinterpret_cast<const char*>(src + i + 64), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(src + i + 72), _MM_HINT_NTA);
        }
        __m128 b0 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i));
        __m128 b1 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i + 4));
        __m128 b2 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i + 8));
        __m128 b3 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i + 12));
        _mm256_stream_ps(dst + i, _mm256_set_m128(b1, b0));
        _mm256_stream_ps(dst + i + 8, _mm256_set_m128(b3, b2));
    }
    for (; i + 7 < n; i += 8) {
        __m128 b0 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i));
        __m128 b1 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i + 4));
        _mm256_stream_ps(dst + i, _mm256_set_m128(b1, b0));
    }
    for (; i < n; ++i) dst[i] = static_cast<float>(src[i]);
    _mm_sfence();
}

template <bool Prefetch>
static inline void cast_d2f_avx2_nt_rows_range(const double* src, float* dst,
                                               int r0, int r1, int width, int stride) {
    if (width == stride) {
        cast_d2f_avx2_nt_range<Prefetch>(
            src + static_cast<long>(r0) * width,
            dst + static_cast<long>(r0) * width,
            static_cast<long>(r1 - r0) * width);
        return;
    }
    for (int r = r0; r < r1; ++r) {
        cast_d2f_avx2_nt_range<Prefetch>(
            src + static_cast<long>(r) * width,
            dst + static_cast<long>(r) * stride,
            width);
    }
}

constexpr double kI24Scale = 4194304.0;
constexpr double kI24Limit = 2.0 - 0.5 / kI24Scale;

static inline bool pack_one_i24(double value, unsigned char* out) {
    if (!std::isfinite(value) || std::fabs(value) >= kI24Limit) return false;
    int scaled = static_cast<int>(std::nearbyint(value * kI24Scale));
    std::memcpy(out, &scaled, 3);
    return true;
}

template <bool NtStore>
static bool pack_i24_avx2_range(const double* input, unsigned char* output, long count) {
    const long first = std::min(count, static_cast<long>((5u * (reinterpret_cast<uintptr_t>(output) & 15u)) & 15u));
    const long end = first + ((count - first) & ~15L);
    for (long i = 0; i < first; ++i) {
        if (!pack_one_i24(input[i], output + 3L * i)) return false;
    }
    const __m256d vscale = _mm256_set1_pd(kI24Scale);
    const __m128i keep = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    __m128i peaks[4] = {_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128()};
    for (long i = first; i < end; i += 16) {
        __m128i group[4];
        for (int j = 0; j < 4; ++j) {
            __m256d x = _mm256_loadu_pd(input + i + 4 * j);
            __m128i packed = _mm256_cvtpd_epi32(_mm256_mul_pd(x, vscale));
            peaks[j] = _mm_max_epu32(peaks[j], _mm_abs_epi32(packed));
            group[j] = _mm_shuffle_epi8(packed, keep);
        }
        auto* out = reinterpret_cast<__m128i*>(output + 3L * i);
        const __m128i v0 = _mm_or_si128(group[0], _mm_slli_si128(group[1], 12));
        const __m128i v1 = _mm_or_si128(_mm_srli_si128(group[1], 4), _mm_slli_si128(group[2], 8));
        const __m128i v2 = _mm_or_si128(_mm_srli_si128(group[2], 8), _mm_slli_si128(group[3], 4));
        if (NtStore) {
            _mm_stream_si128(out, v0);
            _mm_stream_si128(out + 1, v1);
            _mm_stream_si128(out + 2, v2);
        } else {
            _mm_store_si128(out, v0);
            _mm_store_si128(out + 1, v1);
            _mm_store_si128(out + 2, v2);
        }
    }
    if (NtStore) _mm_sfence();
    const __m128i bad_mask = _mm_set1_epi32(-8388608);
    for (int j = 0; j < 4; ++j) {
        if (!_mm_testz_si128(peaks[j], bad_mask)) return false;
    }
    for (long i = end; i < count; ++i) {
        if (!pack_one_i24(input[i], output + 3L * i)) return false;
    }
    return true;
}

class LfSpinPool {
public:
    LfSpinPool() {
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) == 0) {
            for (int c = 0; c < CPU_SETSIZE; ++c) {
                if (CPU_ISSET(c, &set)) cpus_.push_back(c);
            }
        }
        if (cpus_.empty()) cpus_.push_back(0);
        const char* pm = std::getenv("LF_PIN_MAIN");
        if (pm && pm[0] == '1') {
            pin_current(cpus_[0]);
        }
        max_threads_ = std::min<int>(4, static_cast<int>(cpus_.size()));
        if (max_threads_ > 1) {
            for (int id = 1; id < max_threads_; ++id) {
                workers_.emplace_back([this, id]() { worker_loop(id); });
            }
        }
    }

    ~LfSpinPool() {
        shutdown_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            parked_.store(false, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }

    void run_d2f(const double* src, float* dst, long cells, int threads, bool prefetch, bool nt_store = false) {
        const int nt = std::max(1, std::min(threads, max_threads_));
        if (nt == 1 || cells < 32768) {
            if (nt_store) {
                if (prefetch) cast_d2f_avx2_nt_range<true>(src, dst, cells);
                else cast_d2f_avx2_nt_range<false>(src, dst, cells);
            } else {
                if (prefetch) cast_d2f_avx2_range<true>(src, dst, cells);
                else cast_d2f_avx2_range<false>(src, dst, cells);
            }
            return;
        }
        mode_.store((prefetch ? 2 : 0) | (nt_store ? 4 : 0), std::memory_order_relaxed);
        src_ = src; dst_ = dst; cells_ = cells; active_nt_ = nt;
        dispatch();
        long end = ((cells + nt - 1) / nt + 15) & ~15L;
        if (end > cells) end = cells;
        if (nt_store) {
            if (prefetch) cast_d2f_avx2_nt_range<true>(src, dst, end);
            else cast_d2f_avx2_nt_range<false>(src, dst, end);
        } else {
            if (prefetch) cast_d2f_avx2_range<true>(src, dst, end);
            else cast_d2f_avx2_range<false>(src, dst, end);
        }
        while (done_.load(std::memory_order_acquire) < nt - 1) _mm_pause();
    }

    void run_d2f_rows(const double* src, float* dst, int rows, int width, int stride,
                      int threads, bool prefetch, bool nt_store = false) {
        if (width == stride) {
            run_d2f(src, dst, static_cast<long>(rows) * width, threads, prefetch, nt_store);
            return;
        }
        const int nt = std::max(1, std::min(threads, max_threads_));
        if (nt == 1 || rows < 4 || static_cast<long>(rows) * width < 32768) {
            if (nt_store) {
                if (prefetch) cast_d2f_avx2_nt_rows_range<true>(src, dst, 0, rows, width, stride);
                else cast_d2f_avx2_nt_rows_range<false>(src, dst, 0, rows, width, stride);
            } else {
                if (prefetch) cast_d2f_avx2_rows_range<true>(src, dst, 0, rows, width, stride);
                else cast_d2f_avx2_rows_range<false>(src, dst, 0, rows, width, stride);
            }
            return;
        }
        mode_.store((prefetch ? 3 : 1) | (nt_store ? 4 : 0), std::memory_order_relaxed);
        src_ = src; dst_ = dst; rows_ = rows; width_ = width; stride_ = stride; active_nt_ = nt;
        dispatch();
        const int r1 = std::min(rows, (rows + nt - 1) / nt);
        if (nt_store) {
            if (prefetch) cast_d2f_avx2_nt_rows_range<true>(src, dst, 0, r1, width, stride);
            else cast_d2f_avx2_nt_rows_range<false>(src, dst, 0, r1, width, stride);
        } else {
            if (prefetch) cast_d2f_avx2_rows_range<true>(src, dst, 0, r1, width, stride);
            else cast_d2f_avx2_rows_range<false>(src, dst, 0, r1, width, stride);
        }
        while (done_.load(std::memory_order_acquire) < nt - 1) _mm_pause();
    }

    bool run_pack_i24(const double* src, unsigned char* dst, long cells, int threads, bool nt_store) {
        const int nt = std::max(1, std::min(threads, max_threads_));
        if (nt == 1 || cells < 32768) {
            return nt_store ? pack_i24_avx2_range<true>(src, dst, cells)
                            : pack_i24_avx2_range<false>(src, dst, cells);
        }
        pack_ok_.store(1, std::memory_order_relaxed);
        mode_.store(nt_store ? 9 : 8, std::memory_order_relaxed);
        src_ = src; dst_u8_ = dst; cells_ = cells; active_nt_ = nt;
        dispatch();
        long end = ((cells + nt - 1) / nt + 15) & ~15L;
        if (end > cells) end = cells;
        bool ok = nt_store ? pack_i24_avx2_range<true>(src, dst, end)
                           : pack_i24_avx2_range<false>(src, dst, end);
        if (!ok) pack_ok_.store(0, std::memory_order_relaxed);
        while (done_.load(std::memory_order_acquire) < nt - 1) _mm_pause();
        return pack_ok_.load(std::memory_order_acquire) != 0;
    }

private:
    static void pin_current(int cpu) {
        cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
        pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
    }

    void dispatch() {
        done_.store(0, std::memory_order_relaxed);
        const uint64_t g = gen_.load(std::memory_order_relaxed) + 1;
        gen_.store(g, std::memory_order_release);
        if (parked_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(mu_);
            parked_.store(false, std::memory_order_release);
            cv_.notify_all();
        }
    }

    void worker_loop(int id) {
        pin_current(cpus_[id]);
        uint64_t seen = 0;
        auto last_active = std::chrono::steady_clock::now();
        while (!shutdown_.load(std::memory_order_acquire)) {
            const uint64_t g = gen_.load(std::memory_order_acquire);
            if (g != seen) {
                seen = g;
                const int nt = active_nt_;
                if (id < nt) {
                    const int m = mode_.load(std::memory_order_relaxed);
                    if (m >= 8) {
                        const bool nt_s = (m & 1) != 0;
                        const long chunk = ((cells_ + nt - 1) / nt + 15) & ~15L;
                        const long b = static_cast<long>(id) * chunk;
                        const long e = std::min(cells_, b + chunk);
                        if (b < e) {
                            bool ok = nt_s ? pack_i24_avx2_range<true>(src_ + b, dst_u8_ + 3L * b, e - b)
                                           : pack_i24_avx2_range<false>(src_ + b, dst_u8_ + 3L * b, e - b);
                            if (!ok) pack_ok_.store(0, std::memory_order_relaxed);
                        }
                    } else if ((m & 1) == 0) {
                        const bool nt_s = (m & 4) != 0;
                        const bool pf = (m & 2) != 0;
                        const long chunk = ((cells_ + nt - 1) / nt + 15) & ~15L;
                        const long b = static_cast<long>(id) * chunk;
                        const long e = std::min(cells_, b + chunk);
                        if (b < e) {
                            if (nt_s) {
                                if (pf) cast_d2f_avx2_nt_range<true>(src_ + b, dst_ + b, e - b);
                                else cast_d2f_avx2_nt_range<false>(src_ + b, dst_ + b, e - b);
                            } else {
                                if (pf) cast_d2f_avx2_range<true>(src_ + b, dst_ + b, e - b);
                                else cast_d2f_avx2_range<false>(src_ + b, dst_ + b, e - b);
                            }
                        }
                    } else {
                        const bool nt_s = (m & 4) != 0;
                        const bool pf = (m & 2) != 0;
                        const int chunk = (rows_ + nt - 1) / nt;
                        const int r0 = id * chunk;
                        const int r1 = std::min(rows_, r0 + chunk);
                        if (r0 < r1) {
                            if (nt_s) {
                                if (pf) cast_d2f_avx2_nt_rows_range<true>(src_, dst_, r0, r1, width_, stride_);
                                else cast_d2f_avx2_nt_rows_range<false>(src_, dst_, r0, r1, width_, stride_);
                            } else {
                                if (pf) cast_d2f_avx2_rows_range<true>(src_, dst_, r0, r1, width_, stride_);
                                else cast_d2f_avx2_rows_range<false>(src_, dst_, r0, r1, width_, stride_);
                            }
                        }
                    }
                    done_.fetch_add(1, std::memory_order_release);
                }
                last_active = std::chrono::steady_clock::now();
                continue;
            }
            if ((std::chrono::steady_clock::now() - last_active) > std::chrono::milliseconds(200)) {
                std::unique_lock<std::mutex> lk(mu_);
                parked_.store(true, std::memory_order_release);
                cv_.wait(lk, [&]() {
                    return shutdown_.load(std::memory_order_acquire)
                        || gen_.load(std::memory_order_acquire) != seen;
                });
                last_active = std::chrono::steady_clock::now();
            } else {
                _mm_pause();
            }
        }
    }

    std::vector<int> cpus_;
    int max_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> shutdown_{false};
    std::atomic<bool> parked_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_{0};
    std::atomic<int> mode_{0};
    std::atomic<int> pack_ok_{1};
    int active_nt_ = 1, rows_ = 0, width_ = 0, stride_ = 0;
    long cells_ = 0;
    const double* src_ = nullptr;
    float* dst_ = nullptr;
    unsigned char* dst_u8_ = nullptr;
};

static LfSpinPool& v150_pool() {
    static LfSpinPool pool;
    return pool;
}

extern "C" void lf_spin_warmup() {
    (void)v150_pool();
}

static bool lf_use_omp_mode() {
    static int m = -1;
    if (m < 0) {
        const char* env = std::getenv("LF_CAST_MODE");
        m = (env && env[0] == 'o' && env[1] == 'm' && env[2] == 'p') ? 1 : 0;
    }
    return m != 0;
}

extern "C" void lf_cast_d2f_l3(const double* src, float* dst, long cells, int threads, int prefetch) {
    if (lf_use_omp_mode()) {
        if (threads <= 1 || cells < 32768) {
            if (prefetch) cast_d2f_avx2_range<true>(src, dst, cells);
            else cast_d2f_avx2_range<false>(src, dst, cells);
            return;
        }
        #pragma omp parallel num_threads(threads)
        {
            long nt = omp_get_num_threads();
            long id = omp_get_thread_num();
            long chunk = ((cells + nt - 1) / nt + 15) & ~15L;
            long b = id * chunk;
            long e = std::min(cells, b + chunk);
            if (b < e) {
                if (prefetch) cast_d2f_avx2_range<true>(src + b, dst + b, e - b);
                else cast_d2f_avx2_range<false>(src + b, dst + b, e - b);
            }
        }
        return;
    }
    v150_pool().run_d2f(src, dst, cells, threads, prefetch != 0);
}

extern "C" void lf_cast_d2f_rows_l3(const double* src, float* dst, int rows, int width,
                                    int stride, int threads, int prefetch) {
    if (lf_use_omp_mode()) {
        if (width == stride) { lf_cast_d2f_l3(src, dst, static_cast<long>(rows) * width, threads, prefetch); return; }
        if (threads <= 1 || rows < 4 || static_cast<long>(rows) * width < 32768) {
            if (prefetch) cast_d2f_avx2_rows_range<true>(src, dst, 0, rows, width, stride);
            else cast_d2f_avx2_rows_range<false>(src, dst, 0, rows, width, stride);
            return;
        }
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int r = 0; r < rows; ++r) {
            if (prefetch) cast_d2f_avx2_rows_range<true>(src, dst, r, r + 1, width, stride);
            else cast_d2f_avx2_rows_range<false>(src, dst, r, r + 1, width, stride);
        }
        return;
    }
    v150_pool().run_d2f_rows(src, dst, rows, width, stride, threads, prefetch != 0);
}

extern "C" void lf_cast_d2f_l3_nt(const double* src, float* dst, long cells, int threads, int prefetch) {
    v150_pool().run_d2f(src, dst, cells, threads, prefetch != 0, true);
}

extern "C" void lf_cast_d2f_rows_l3_nt(const double* src, float* dst, int rows, int width,
                                       int stride, int threads, int prefetch) {
    v150_pool().run_d2f_rows(src, dst, rows, width, stride, threads, prefetch != 0, true);
}

extern "C" int lf_pack_grid_i24(const double* src, unsigned char* dst, long cells,
                                int threads, int nt_store) {
    return v150_pool().run_pack_i24(src, dst, cells, threads, nt_store != 0) ? 1 : 0;
}
