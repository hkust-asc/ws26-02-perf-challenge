#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif

// The conversion's range check is part of the packer. A failed check means
// the caller must use the original doubles before accepting either result.
namespace host {
#ifdef __AVX2__
inline __m256i convert8(const double* x, __m256d scale, __m256i& peak) {
    auto lo = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(x), scale));
    auto hi = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(x + 4), scale));
    auto v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    // Out-of-range conversions give INT_MIN, and abs(INT_MIN) remains
    // 0x80000000. Its unsigned magnitude is larger than either limit.
    peak = _mm256_max_epu32(peak, _mm256_abs_epi32(v));
    return v;
}

inline void store24(unsigned char* dst, __m256i v) {
    const auto mask = _mm256_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, 0, 1, 2, 4,
                                       5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    auto packed = _mm256_shuffle_epi8(v, mask);
    auto a = _mm256_castsi256_si128(packed), b = _mm256_extracti128_si256(packed, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_or_si128(a, _mm_slli_si128(b, 12)));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + 16), _mm_srli_si128(b, 4));
}
#endif

template <int Bytes> inline bool pack(const double* src, unsigned char* dst, int count, int workers = 2) {
    constexpr double limit = Bytes == 3 ? 1.999 : 7.999;
    constexpr double scale = Bytes == 3 ? 0x1p22 : 0x1p28;
    int failed = 0;
    if (count < 8192) workers = 1;
#pragma omp parallel num_threads(workers) reduction(| : failed) if (workers > 1)
    {
        int tid = 0, nthreads = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nthreads = omp_get_num_threads();
#endif
        int groups = count / 8;
        int i = 8 * ((groups * tid) / nthreads);
        int end = tid + 1 == nthreads ? count : 8 * ((groups * (tid + 1)) / nthreads);
#ifdef __AVX2__
        auto peak = _mm256_setzero_si256();
        for (; i + 8 <= end; i += 8) {
            const auto data = convert8(src + i, _mm256_set1_pd(scale), peak);
            if constexpr (Bytes == 3)
                store24(dst + 3 * i, data);
            else
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 4 * i), data);
        }
        const auto bound = _mm256_set1_epi32(int(limit * scale));
        auto excess = _mm256_sub_epi32(_mm256_max_epu32(bound, peak), bound);
        failed |= !_mm256_testz_si256(excess, excess);
#endif
        for (; i < end; ++i) {
            if (std::abs(src[i]) > limit) {
                failed |= 1;
                continue;
            }
            auto value = int32_t(std::nearbyint(src[i] * scale));
            std::memcpy(dst + Bytes * i, &value, Bytes);
        }
    }
    return !failed;
}
} // namespace host
