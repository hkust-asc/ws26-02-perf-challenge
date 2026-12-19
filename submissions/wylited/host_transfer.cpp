#include "legacyflow.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <sched.h>

namespace {

static constexpr double INT24_MAX_D = 8388607.0;
static constexpr double INT24_RANGE_D = 2.0;
static constexpr double INT24_Q_SCALE = INT24_MAX_D / INT24_RANGE_D;
static constexpr double INT24_DEQ_SCALE = INT24_RANGE_D / INT24_MAX_D;
static constexpr double INT30_SCALE = 1073741824.0;  // 2^30

static int get_hw_threads() {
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
        cached = std::max(1, std::min(cnt, mx));
        if (const char* env_cpus = std::getenv("SLURM_CPUS_PER_TASK")) {
            int s = std::atoi(env_cpus);
            if (s > 0) cached = std::min(cached, s);
        }
    }
    return cached;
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

static inline int32_t load_i24_scalar(const uint8_t* p) {
    uint32_t u = static_cast<uint32_t>(p[0]) |
                 (static_cast<uint32_t>(p[1]) << 8) |
                 (static_cast<uint32_t>(p[2]) << 16);
    return static_cast<int32_t>(u << 8) >> 8;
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

    const int nt = get_hw_threads();
    const __m256i abs_mask = _mm256_set1_epi64x(0x7fffffffffffffffLL);
    const __m256i exp_mask = _mm256_set1_epi64x(0x7ff0000000000000LL);

    double global_max = 0.0;
    int global_finite = 1;

    const size_t vec_end = n & ~static_cast<size_t>(7);

#pragma omp parallel num_threads(nt) if (n >= 65536) reduction(max : global_max) reduction(& : global_finite)
    {
        __m256d vmax = _mm256_setzero_pd();
        __m256i vbad = _mm256_setzero_si256();
        double local_max = 0.0;
        int local_finite = 1;

#pragma omp for schedule(static)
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

            __m128 f0 = _mm256_cvtpd_ps(d0);
            __m128 f1 = _mm256_cvtpd_ps(d1);
            _mm_storeu_ps(dst + i, f0);
            _mm_storeu_ps(dst + i + 4, f1);
        }

        if (_mm256_movemask_pd(_mm256_castsi256_pd(vbad)) != 0) {
            local_finite = 0;
        }
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, vmax);
        local_max = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));

        global_max = std::max(global_max, local_max);
        global_finite &= local_finite;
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

void host_f32_to_f64(const float* src, double* dst, size_t n) {
    const int nt = get_hw_threads();
    const size_t vec_end = n & ~static_cast<size_t>(7);

#pragma omp parallel for num_threads(nt) schedule(static) if (n >= 65536)
    for (size_t i = 0; i < vec_end; i += 8) {
        __m128 f0 = _mm_loadu_ps(src + i);
        __m128 f1 = _mm_loadu_ps(src + i + 4);
        __m256d d0 = _mm256_cvtps_pd(f0);
        __m256d d1 = _mm256_cvtps_pd(f1);
        _mm256_storeu_pd(dst + i, d0);
        _mm256_storeu_pd(dst + i + 4, d1);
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

    const int nt = get_hw_threads();
    const __m256i abs_mask = _mm256_set1_epi64x(0x7fffffffffffffffLL);
    const __m256i exp_mask = _mm256_set1_epi64x(0x7ff0000000000000LL);
    const __m256d vqscale = _mm256_set1_pd(INT24_Q_SCALE);
    const __m128i vmin_q = _mm_set1_epi32(-8388607);
    const __m128i vmax_q = _mm_set1_epi32(8388607);

    double global_max = 0.0;
    int global_finite = 1;

    const size_t n4 = n >> 2;
    uint32_t* dst_w = reinterpret_cast<uint32_t*>(dst3);

#pragma omp parallel num_threads(nt) if (n >= 65536) reduction(max : global_max) reduction(& : global_finite)
    {
        __m256d vmax = _mm256_setzero_pd();
        __m256i vbad = _mm256_setzero_si256();
        double local_max = 0.0;
        int local_finite = 1;

#pragma omp for schedule(static)
        for (size_t g = 0; g < n4; ++g) {
            size_t i = g << 2;
            __m256d d0 = _mm256_loadu_pd(src + i);
            __m256i i0 = _mm256_castpd_si256(d0);
            __m256i inf0 = _mm256_cmpeq_epi64(_mm256_and_si256(i0, exp_mask), exp_mask);
            vbad = _mm256_or_si256(vbad, inf0);
            __m256d a0 = _mm256_castsi256_pd(_mm256_and_si256(i0, abs_mask));
            vmax = _mm256_max_pd(vmax, a0);

            __m128i qi = _mm256_cvtpd_epi32(_mm256_mul_pd(d0, vqscale));
            qi = _mm_max_epi32(vmin_q, _mm_min_epi32(vmax_q, qi));
            alignas(16) int32_t q[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(q), qi);
            uint32_t u0 = static_cast<uint32_t>(q[0]) & 0xFFFFFFu;
            uint32_t u1 = static_cast<uint32_t>(q[1]) & 0xFFFFFFu;
            uint32_t u2 = static_cast<uint32_t>(q[2]) & 0xFFFFFFu;
            uint32_t u3 = static_cast<uint32_t>(q[3]) & 0xFFFFFFu;
            dst_w[g * 3 + 0] = u0 | (u1 << 24);
            dst_w[g * 3 + 1] = (u1 >> 8) | (u2 << 16);
            dst_w[g * 3 + 2] = (u2 >> 16) | (u3 << 8);
        }

        if (_mm256_movemask_pd(_mm256_castsi256_pd(vbad)) != 0) {
            local_finite = 0;
        }
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, vmax);
        local_max = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));

        global_max = std::max(global_max, local_max);
        global_finite &= local_finite;
    }

    for (size_t i = n4 << 2; i < n; ++i) {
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

void host_int24_to_f64(const uint8_t* src3, double* dst, size_t n) {
    const int nt = get_hw_threads();
    const size_t n4 = n >> 2;
    const uint32_t* src_w = reinterpret_cast<const uint32_t*>(src3);
    const __m256d vdeq = _mm256_set1_pd(INT24_DEQ_SCALE);

#pragma omp parallel for num_threads(nt) schedule(static) if (n >= 65536)
    for (size_t g = 0; g < n4; ++g) {
        uint32_t w0 = src_w[g * 3 + 0];
        uint32_t w1 = src_w[g * 3 + 1];
        uint32_t w2 = src_w[g * 3 + 2];
        int32_t q0 = static_cast<int32_t>(w0 << 8) >> 8;
        int32_t q1 = static_cast<int32_t>(((w0 >> 24) | (w1 << 8)) << 8) >> 8;
        int32_t q2 = static_cast<int32_t>(((w1 >> 16) | (w2 << 16)) << 8) >> 8;
        int32_t q3 = static_cast<int32_t>(w2) >> 8;
        __m128i qi = _mm_set_epi32(q3, q2, q1, q0);
        __m256d dv = _mm256_mul_pd(_mm256_cvtepi32_pd(qi), vdeq);
        _mm256_storeu_pd(dst + (g << 2), dv);
    }

    for (size_t i = n4 << 2; i < n; ++i) {
        dst[i] = static_cast<double>(load_i24_scalar(src3 + i * 3)) * INT24_DEQ_SCALE;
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

    const int nt = get_hw_threads();
    const __m256i abs_mask = _mm256_set1_epi64x(0x7fffffffffffffffLL);
    const __m256i exp_mask = _mm256_set1_epi64x(0x7ff0000000000000LL);
    const int d_vec_end = D & ~3;

    double global_max = 0.0;
    int global_finite = 1;

#pragma omp parallel num_threads(nt) if (static_cast<size_t>(rows) * D >= 32768) reduction(max : global_max) reduction(& : global_finite)
    {
        double local_max = 0.0;
        int local_finite = 1;

#pragma omp for schedule(static)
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
                local_finite = 0;
                dst_scale[r] = 0.0;
                continue;
            }
            local_max = std::max(local_max, rmax);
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

        global_max = std::max(global_max, local_max);
        global_finite &= local_finite;
    }

    *out_max_abs = global_max;
    *out_all_finite = global_finite;
}

void host_prefault_omp(double* dst, size_t n) {
    if (n == 0) return;
    const int nt = get_hw_threads();
    const size_t stride = 512;  // 4096 bytes / 8 bytes = 1 double per page
    const size_t npages = (n + stride - 1) / stride;
#pragma omp parallel for num_threads(nt) schedule(static) if (npages >= 64)
    for (size_t p = 0; p < npages; ++p) {
        dst[p * stride] = 0.0;
    }
}

void host_memcpy_omp(void* dst, const void* src, size_t bytes) {
    if (bytes < 524288) {
        std::memcpy(dst, src, bytes);
        return;
    }
    const int nt = get_hw_threads();
    char* d = static_cast<char*>(dst);
    const char* s = static_cast<const char*>(src);
    const size_t chunk = 262144;
    const size_t nchunks = (bytes + chunk - 1) / chunk;
#pragma omp parallel for num_threads(nt) schedule(static)
    for (size_t c = 0; c < nchunks; ++c) {
        size_t off = c * chunk;
        size_t len = std::min(chunk, bytes - off);
        std::memcpy(d + off, s + off, len);
    }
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
