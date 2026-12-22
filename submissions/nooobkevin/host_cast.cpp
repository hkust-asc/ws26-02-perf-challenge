#include <cstdint>
#include <immintrin.h>
#include <omp.h>

static int cast_threads = 1;

extern "C" void lf_set_cast_threads(int threads) {
    cast_threads = threads < 1 ? 1 : (threads > 4 ? 4 : threads);
}

static inline __m256 cvt8_pd_ps(const double* source) {
    const __m128 low = _mm256_cvtpd_ps(_mm256_loadu_pd(source));
    const __m128 high = _mm256_cvtpd_ps(_mm256_loadu_pd(source + 4));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(low), high, 1);
}

static inline void stream_d2f_range(const double* input, float* output, long cells) {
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
