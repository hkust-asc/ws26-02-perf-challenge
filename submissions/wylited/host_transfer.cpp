#include "legacyflow.h"
#include "codec20.h"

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
        // Packed AVX2 streaming conversions are memory-bandwidth bound here:
        // measured 1/2/4/8 threads = 10.46/10.53/10.96/11.38 ms on the vB
        // stencil workload, so keep the host conversion single-threaded.
        cached = 1;
        // Measurement hook (never set in production runs): lets the thread
        // count be swept without recompiling.
        if (const char* env_nt = std::getenv("LF_HW_THREADS")) {
            int s = std::atoi(env_nt);
            if (s > 0 && s <= mx) cached = s;
        }
    }
    return cached;
}

static int get_decode_threads() {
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
        int actual = std::max(1, std::min(cnt, mx));
        if (const char* env_cpus = std::getenv("SLURM_CPUS_PER_TASK")) {
            int s = std::atoi(env_cpus);
            if (s > 0) actual = std::min(actual, s);
        }
        cached = std::min(4, actual);
        if (const char* env_nt = std::getenv("LF_HW_THREADS")) {
            int s = std::atoi(env_nt);
            if (s > 0 && s <= mx) cached = s;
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

static inline int32_t sx24(uint32_t u) {
    return static_cast<int32_t>(u << 8) >> 8;
}

static inline __m128i decode4_i24(const uint8_t* p) {
    uint32_t w0, w1, w2;
    std::memcpy(&w0, p, 4);
    std::memcpy(&w1, p + 4, 4);
    std::memcpy(&w2, p + 8, 4);
    uint32_t u0 = w0;
    uint32_t u1 = (w0 >> 24) | (w1 << 8);
    uint32_t u2 = (w1 >> 16) | (w2 << 16);
    uint32_t u3 = w2 >> 8;
    return _mm_set_epi32(sx24(u3), sx24(u2), sx24(u1), sx24(u0));
}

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

void host_f32_to_f64(const float* src, double* dst, size_t n, bool use_nt) {
    if (n == 0) return;
    const int nt = get_decode_threads();
    uintptr_t daddr = reinterpret_cast<uintptr_t>(dst);
    const bool nt_store = use_nt && (n >= 65536) && ((daddr & 7u) == 0);
    const size_t mis = static_cast<size_t>(daddr & 31u);
    const size_t prefix = nt_store ? (mis ? std::min(n, (32 - mis) / sizeof(double)) : 0) : 0;
    const size_t rem = n - prefix;
    const size_t vec_count = rem & ~static_cast<size_t>(7);
    const size_t vec_end = prefix + vec_count;

    for (size_t i = 0; i < prefix; ++i) dst[i] = static_cast<double>(src[i]);

    if (vec_count > 0) {
#pragma omp parallel num_threads(nt) if (n >= 65536 && !omp_in_parallel())
        {
#pragma omp for schedule(static)
            for (size_t i = prefix; i < vec_end; i += 8) {
                __m128 f0 = _mm_loadu_ps(src + i);
                __m128 f1 = _mm_loadu_ps(src + i + 4);
                __m256d d0 = _mm256_cvtps_pd(f0);
                __m256d d1 = _mm256_cvtps_pd(f1);
                if (nt_store) {
                    _mm256_stream_pd(dst + i, d0);
                    _mm256_stream_pd(dst + i + 4, d1);
                } else {
                    _mm256_storeu_pd(dst + i, d0);
                    _mm256_storeu_pd(dst + i + 4, d1);
                }
            }
            if (nt_store) _mm_sfence();
        }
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
    const __m128i pack_mask = _mm_setr_epi8(
        0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);

    double global_max = 0.0;
    int global_finite = 1;

    // Pack 16 doubles (four 4-element AVX groups) into 48 contiguous bytes
    // and emit three aligned 16-byte stores.  When the destination staging
    // buffer is aligned (the normal pinned-staging path), use non-temporal
    // stores to avoid RFO read traffic on the large output buffer.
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

#pragma omp parallel num_threads(nt) if (n16 >= 4096) reduction(max : global_max) reduction(& : global_finite)
    {
        __m256d vmax = _mm256_setzero_pd();
        __m256i vbad = _mm256_setzero_si256();
        double local_max = 0.0;
        int local_finite = 1;

#pragma omp for schedule(static)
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

        if (_mm256_movemask_pd(_mm256_castsi256_pd(vbad)) != 0) {
            local_finite = 0;
        }
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, vmax);
        local_max = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));

        global_max = std::max(global_max, local_max);
        global_finite &= local_finite;
        if (nt_store) _mm_sfence();
    }

    // Remaining elements (<16): preserve the original vector-then-scalar tail
    // semantics (clamped vector groups, zero for non-finite scalar values).
    size_t i = n16 << 4;
    for (; i + 4 <= n; i += 4) {
        __m256d d0 = _mm256_loadu_pd(src + i);
        __m256i i0 = _mm256_castpd_si256(d0);
        if (_mm256_movemask_pd(_mm256_castsi256_pd(
                _mm256_cmpeq_epi64(_mm256_and_si256(i0, exp_mask), exp_mask))) != 0) {
            global_finite = 0;
        }
        __m256d a0 = _mm256_castsi256_pd(_mm256_and_si256(i0, abs_mask));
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
    const int nt = get_decode_threads();
    const uint32_t* src_w = reinterpret_cast<const uint32_t*>(src_buf);
    const bool nt_store = use_nt && (n >= 65536) &&
                          ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0);
    const __m256 vscale = _mm256_set1_ps(lf20::SCALE_DEC_F);
    const __m256 v05 = _mm256_set1_ps(0.5f);
    const __m256 v01f = _mm256_set1_ps(0.1f);
    const __m256i vb0 = _mm256_set1_epi32(static_cast<int>(lf20::B0));
    const __m256i v8 = _mm256_set1_epi32(8);
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i vmaskf = _mm256_set1_epi32(0xF);
    const __m256i vmask7 = _mm256_set1_epi32(7);
    const __m128i vmask16 = _mm_set1_epi32(0xFFFF);

    const size_t nfull = n >> 3;
#pragma omp parallel num_threads(nt) if (n >= 65536 && !omp_in_parallel())
    {
#pragma omp for schedule(static)
        for (size_t g = 0; g < nfull; ++g) {
            const uint32_t* gp = src_w + g * lf20::WORDS_PER_GROUP;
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

// -----------------------------------------------------------------------------
// v12 fast grid & feature packers (AVX2, inline range/NaN/Inf checks)
// -----------------------------------------------------------------------------
static constexpr double TRIPLET_SCALE = 682000.0;
static constexpr double TRIPLET_LIMIT = 1.537;       // strictly < 1048575 / 682000
static constexpr double FAST_I24_SCALE = 4194304.0;  // 2^22
static constexpr double FAST_I24_LIMIT = 2.0 - 0.5 / FAST_I24_SCALE;
static constexpr double FAST_FEAT_SCALE = 268435456.0; // 2^28

static inline void lf_prefetch_in(const double* input, size_t i, size_t end, size_t ahead = 96) {
    if (end - i >= ahead + 16) {
        __builtin_prefetch(input + i + ahead, 0, 0);
        __builtin_prefetch(input + i + ahead + 8, 0, 0);
    }
}

static inline bool pack_triplet_scalar(const double* s, uint8_t* out) {
    double v0 = s[0], v1 = s[1], v2 = s[2];
    if (!(std::fabs(v0) < TRIPLET_LIMIT && std::fabs(v1) < TRIPLET_LIMIT && std::fabs(v2) < TRIPLET_LIMIT))
        return false;
    int32_t q0 = static_cast<int32_t>(std::nearbyint(v0 * TRIPLET_SCALE)) + 1048576;
    int32_t q1 = static_cast<int32_t>(std::nearbyint(v1 * TRIPLET_SCALE)) + 1048576;
    int32_t q2 = static_cast<int32_t>(std::nearbyint(v2 * (2.0 * TRIPLET_SCALE))) + 2097152;
    uint32_t w0 = (static_cast<uint32_t>(q0) << 11) | (static_cast<uint32_t>(q2) & 2047u);
    uint32_t w1 = (static_cast<uint32_t>(q1) << 11) | ((static_cast<uint32_t>(q2) >> 11) & 2047u);
    std::memcpy(out, &w0, 4);
    std::memcpy(out + 4, &w1, 4);
    return true;
}

static inline bool pack_i24_scalar_v12(double v, uint8_t* out) {
    if (!(std::fabs(v) < FAST_I24_LIMIT)) return false;
    int32_t q = static_cast<int32_t>(std::nearbyint(v * FAST_I24_SCALE));
    uint32_t u = static_cast<uint32_t>(q);
    out[0] = static_cast<uint8_t>(u & 0xFFu);
    out[1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
    out[2] = static_cast<uint8_t>((u >> 16) & 0xFFu);
    return true;
}

bool host_pack_grid_triplets(
    const double* src,
    uint8_t* dst,
    size_t count,
    bool cached,
    size_t total_remaining) {
    const size_t end48 = (count / 48) * 48;
    const __m256d vunit = _mm256_set1_pd(TRIPLET_SCALE);
    const __m256d vunit2 = _mm256_set1_pd(2.0 * TRIPLET_SCALE);
    const __m256d vcenter = _mm256_set1_pd(1048576.0);
    const __m256d vcenter2 = _mm256_set1_pd(2097152.0);
    const __m128i vmask11 = _mm_set1_epi32(2047);
    const __m128i vfail_ab = _mm_set1_epi32(-2097152); // 0xFFE00000
    const __m128i vfail_c  = _mm_set1_epi32(-4194304); // 0xFFC00000

    __m128i seen_ab = _mm_setzero_si128();
    __m128i seen_c  = _mm_setzero_si128();
    for (size_t i = 0; i < end48; i += 48) {
        lf_prefetch_in(src, i, total_remaining, 64);
        lf_prefetch_in(src, i + 16, total_remaining, 64);
        lf_prefetch_in(src, i + 32, total_remaining, 64);
        auto* od = reinterpret_cast<__m128i*>(dst + (i / 48) * 128);
        #pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const double* p = src + i + j * 4;
            __m256d x = _mm256_loadu_pd(p);
            __m256d y = _mm256_loadu_pd(p + 16);
            __m256d z = _mm256_loadu_pd(p + 32);
            __m128i a = _mm256_cvtpd_epi32(_mm256_fmadd_pd(x, vunit, vcenter));
            __m128i b = _mm256_cvtpd_epi32(_mm256_fmadd_pd(y, vunit, vcenter));
            __m128i c = _mm256_cvtpd_epi32(_mm256_fmadd_pd(z, vunit2, vcenter2));
            seen_ab = _mm_or_si128(seen_ab, _mm_or_si128(a, b));
            seen_c  = _mm_or_si128(seen_c, c);
            __m128i w0 = _mm_or_si128(_mm_slli_epi32(a, 11), _mm_and_si128(c, vmask11));
            __m128i w1 = _mm_or_si128(_mm_slli_epi32(b, 11), _mm_srli_epi32(c, 11));
            if (cached) {
                _mm_storeu_si128(od + j, w0);
                _mm_storeu_si128(od + 4 + j, w1);
            } else {
                _mm_stream_si128(od + j, w0);
                _mm_stream_si128(od + 4 + j, w1);
            }
        }
    }
    if (!cached) _mm_sfence();
    if (!_mm_testz_si128(seen_ab, vfail_ab) || !_mm_testz_si128(seen_c, vfail_c)) return false;

    uint8_t* tail = dst + (end48 / 48) * 128;
    for (size_t i = end48; i < count; ++i) {
        if (!pack_i24_scalar_v12(src[i], tail + (i - end48) * 3)) return false;
    }
    return true;
}

bool host_pack_grid_i24_fast(
    const double* src,
    uint8_t* dst,
    size_t count,
    bool cached,
    size_t total_remaining) {
    const size_t end16 = (count / 16) * 16;
    const __m256d vscale = _mm256_set1_pd(FAST_I24_SCALE);
    const __m128i vfail = _mm_set1_epi32(-8388608);  // 0xFF800000
    const __m128i sh0 = _mm_setr_epi8(0,1,2, 4,5,6, 8,9,10, 12,13,14, -1,-1,-1,-1);
    const __m128i sh1 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 0,1,2, 4);
    const __m128i sh2 = _mm_setr_epi8(5,6, 8,9,10, 12,13,14, -1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i sh3 = _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1, 0,1,2, 4,5,6, 8,9);
    const __m128i sh4 = _mm_setr_epi8(10, 12,13,14, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i sh5 = _mm_setr_epi8(-1,-1,-1,-1, 0,1,2, 4,5,6, 8,9,10, 12,13,14);

    auto convert = [&](size_t first, size_t stop) -> bool {
        __m128i peak = _mm_setzero_si128();
        for (size_t i = first; i < stop; i += 16) {
            lf_prefetch_in(src, i, total_remaining, 96);
            lf_prefetch_in(src, i + 8, total_remaining, 96);
            __m128i q0 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 0), vscale));
            __m128i q1 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 4), vscale));
            __m128i q2 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 8), vscale));
            __m128i q3 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 12), vscale));
            peak = _mm_or_si128(peak, _mm_abs_epi32(q0));
            peak = _mm_or_si128(peak, _mm_abs_epi32(q1));
            peak = _mm_or_si128(peak, _mm_abs_epi32(q2));
            peak = _mm_or_si128(peak, _mm_abs_epi32(q3));
            __m128i a = _mm_or_si128(_mm_shuffle_epi8(q0, sh0), _mm_shuffle_epi8(q1, sh1));
            __m128i b = _mm_or_si128(_mm_shuffle_epi8(q1, sh2), _mm_shuffle_epi8(q2, sh3));
            __m128i c = _mm_or_si128(_mm_shuffle_epi8(q2, sh4), _mm_shuffle_epi8(q3, sh5));
            auto* od = reinterpret_cast<__m128i*>(dst + i * 3);
            if (cached) {
                _mm_storeu_si128(od + 0, a);
                _mm_storeu_si128(od + 1, b);
                _mm_storeu_si128(od + 2, c);
            } else {
                _mm_stream_si128(od + 0, a);
                _mm_stream_si128(od + 1, b);
                _mm_stream_si128(od + 2, c);
            }
        }
        if (!cached) _mm_sfence();
        return _mm_testz_si128(peak, vfail) != 0;
    };

    int invalid = 0;
    static const int sf_nt2 = std::getenv("LF_SF_THREADS") ? std::max(1, std::atoi(std::getenv("LF_SF_THREADS"))) : 1;
    if (sf_nt2 == 1 || omp_in_parallel() || end16 < 49152) {
        invalid = !convert(0, end16);
    } else {
        #pragma omp parallel num_threads(sf_nt2) reduction(|:invalid)
        {
            int tid = omp_get_thread_num();
            int nt = omp_get_num_threads();
            size_t ng = end16 / 16;
            size_t a = ((ng * tid) / nt) * 16;
            size_t b = ((ng * (tid + 1)) / nt) * 16;
            invalid |= !convert(a, b);
        }
    }
    if (invalid) return false;
    for (size_t i = end16; i < count; ++i) {
        if (!pack_i24_scalar_v12(src[i], dst + i * 3)) return false;
    }
    return true;
}

bool host_pack_features_i32(
    const double* src,
    int32_t* dst,
    size_t count,
    bool cached,
    size_t total_remaining) {
    const size_t end16 = (count / 16) * 16;
    const __m256d vscale = _mm256_set1_pd(FAST_FEAT_SCALE);
    const __m128i lim = _mm_set1_epi32(2013265920); // 7.5 * 2^28
    const __m128i signbit = _mm_set1_epi32(static_cast<int32_t>(0x80000000u));
    auto convert = [&](size_t first, size_t stop) -> bool {
        __m128i p0 = _mm_setzero_si128();
        __m128i p1 = _mm_setzero_si128();
        __m128i p2 = _mm_setzero_si128();
        __m128i p3 = _mm_setzero_si128();
        for (size_t i = first; i < stop; i += 16) {
            lf_prefetch_in(src, i, total_remaining, 96);
            lf_prefetch_in(src, i + 8, total_remaining, 96);
            __m128i q0 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 0), vscale));
            __m128i q1 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 4), vscale));
            __m128i q2 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 8), vscale));
            __m128i q3 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 12), vscale));
            p0 = _mm_max_epu32(p0, _mm_abs_epi32(q0));
            p1 = _mm_max_epu32(p1, _mm_abs_epi32(q1));
            p2 = _mm_max_epu32(p2, _mm_abs_epi32(q2));
            p3 = _mm_max_epu32(p3, _mm_abs_epi32(q3));
            auto* od = reinterpret_cast<__m128i*>(dst + i);
            if (cached) {
                _mm_storeu_si128(od + 0, q0);
                _mm_storeu_si128(od + 1, q1);
                _mm_storeu_si128(od + 2, q2);
                _mm_storeu_si128(od + 3, q3);
            } else {
                _mm_stream_si128(od + 0, q0);
                _mm_stream_si128(od + 1, q1);
                _mm_stream_si128(od + 2, q2);
                _mm_stream_si128(od + 3, q3);
            }
        }
        if (!cached) _mm_sfence();
        __m128i peak = _mm_max_epu32(_mm_max_epu32(p0, p1), _mm_max_epu32(p2, p3));
        return _mm_testz_si128(peak, signbit) != 0 &&
               _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(lim, peak))) == 0xF;
    };
    int invalid = 0;
    if (omp_in_parallel() || cached || end16 < 32768) {
        invalid = !convert(0, end16);
    } else {
        #pragma omp parallel num_threads(4) reduction(|:invalid)
        {
            int tid = omp_get_thread_num();
            int nt = omp_get_num_threads();
            size_t ng = end16 / 16;
            size_t a = ((ng * tid) / nt) * 16;
            size_t b = ((ng * (tid + 1)) / nt) * 16;
            invalid |= !convert(a, b);
        }
    }
    if (invalid) return false;
    for (size_t i = end16; i < count; ++i) {
        double v = src[i];
        if (!(std::fabs(v) < 7.5)) return false;
        dst[i] = static_cast<int32_t>(std::nearbyint(v * FAST_FEAT_SCALE));
    }
    return true;
}

bool host_pack_features_i32_fast(
    const double* src,
    int32_t* dst,
    size_t count,
    bool cached,
    size_t total_remaining) {
    const size_t end16 = (count / 16) * 16;
    const __m256d vscale = _mm256_set1_pd(FAST_FEAT_SCALE);
    for (size_t i = 0; i < end16; i += 16) {
        lf_prefetch_in(src, i, total_remaining, 96);
        lf_prefetch_in(src, i + 8, total_remaining, 96);
        __m128i q0 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 0), vscale));
        __m128i q1 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 4), vscale));
        __m128i q2 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 8), vscale));
        __m128i q3 = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(src + i + 12), vscale));
        auto* od = reinterpret_cast<__m128i*>(dst + i);
        if (cached) {
            _mm_storeu_si128(od + 0, q0);
            _mm_storeu_si128(od + 1, q1);
            _mm_storeu_si128(od + 2, q2);
            _mm_storeu_si128(od + 3, q3);
        } else {
            _mm_stream_si128(od + 0, q0);
            _mm_stream_si128(od + 1, q1);
            _mm_stream_si128(od + 2, q2);
            _mm_stream_si128(od + 3, q3);
        }
    }
    if (!cached) _mm_sfence();
    for (size_t i = end16; i < count; ++i) {
        dst[i] = _mm_cvtsd_si32(_mm_set_sd(src[i] * FAST_FEAT_SCALE));
    }
    return true;
}
