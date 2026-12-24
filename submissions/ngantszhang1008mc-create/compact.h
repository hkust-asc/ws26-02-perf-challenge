#pragma once
#include <cstdint>
#include <cstring>

// Three bytes cover sign, six exponent bits and seventeen fraction bits.
// Dropping values smaller than 2^-25 costs at most 3e-8 absolute error.
// A rounded nonzero value loses at most 2^-18 of its magnitude.
#ifdef __CUDACC__
#define CODEC_INLINE __host__ __device__ __forceinline__
#else
#define CODEC_INLINE inline
#endif
namespace compact {
constexpr unsigned bias = 102u << 23;
constexpr unsigned limit = bias + (1u << 29);

CODEC_INLINE unsigned encode_bits(unsigned bits) {
    const unsigned mag = bits & 0x7fffffffu;
    if (mag <= bias) return 0;
    return ((bits >> 8) & 0x800000u) | ((mag - bias + 32u) >> 6);
}

CODEC_INLINE unsigned decode_bits(unsigned code) {
    const unsigned mag = code & 0x7fffffu;
    return mag ? (bias + (mag << 6)) | ((code & 0x800000u) << 8) : 0u;
}
} // namespace compact
#undef CODEC_INLINE

#ifndef __CUDACC__
#ifdef __AVX2__
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
namespace compact {
inline double decode_one(const unsigned char* src) {
    unsigned code = unsigned(src[0]) | (unsigned(src[1]) << 8) | (unsigned(src[2]) << 16);
    unsigned bits = decode_bits(code);
    float x;
    std::memcpy(&x, &bits, 4);
    return x;
}

inline void expand(const unsigned char* src, double* out, int count) {
#ifdef _OPENMP
    const int workers = count >= 65536 && !omp_in_parallel() ? 3 : 1;
#else
    const int workers = 1;
#endif
#pragma omp parallel num_threads(workers) if (workers > 1)
    {
        int tid = 0, nthreads = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nthreads = omp_get_num_threads();
#endif
        int i = count * tid / nthreads;
        int end = count * (tid + 1) / nthreads;
#ifdef __AVX2__
        while (i < end && (reinterpret_cast<uintptr_t>(out + i) & 31)) {
            out[i] = decode_one(src + 3 * i);
            ++i;
        }
        const auto mask = _mm256_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1, 4, 5, 6,
                                           -1, 7, 8, 9, -1, 10, 11, 12, -1, 13, 14, 15, -1);
        for (; i + 8 <= end; i += 8) {
            auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 3 * i));
            auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 3 * i + 8));
            auto v = _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
            auto code = _mm256_shuffle_epi8(v, mask);
            auto m = _mm256_and_si256(code, _mm256_set1_epi32(0x7fffff));
            auto sign = _mm256_slli_epi32(_mm256_and_si256(code, _mm256_set1_epi32(0x800000)), 8);
            auto value = _mm256_add_epi32(_mm256_slli_epi32(m, 6), _mm256_set1_epi32(bias));
            auto nz = _mm256_or_si256(value, sign);
            auto zero = _mm256_cmpeq_epi32(m, _mm256_setzero_si256());
            auto p = _mm256_castsi256_ps(_mm256_andnot_si256(zero, nz));
            _mm256_stream_pd(out + i, _mm256_cvtps_pd(_mm256_castps256_ps128(p)));
            _mm256_stream_pd(out + i + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(p, 1)));
        }
        _mm_sfence();
#endif
        for (; i < end; ++i) out[i] = decode_one(src + 3 * i);
    }
}
} // namespace compact
#endif
