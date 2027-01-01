// CPU side of the packed transfers, kept apart because nvcc 12.4 cannot parse this header from GCC 13.
#include "pack.h"
#include <immintrin.h>
#include <cmath>
#include <cstddef>

// Returns false if some value does not fit, so the chunk must be sent as FP64.
__attribute__((target("avx2"))) bool pack_host(const double* v, int* q, int n) {
    const __m256d one = _mm256_set1_pd(IN_ONE), top = _mm256_set1_pd(IN_MAX - 1e-6), sign = _mm256_set1_pd(-0.0);
    __m256d big = _mm256_setzero_pd();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d x = _mm256_loadu_pd(v + i);
        big = _mm256_or_pd(big, _mm256_cmp_pd(_mm256_andnot_pd(sign, x), top, _CMP_NLT_UQ));
        _mm_storeu_si128((__m128i*)(q + i), _mm256_cvtpd_epi32(_mm256_mul_pd(x, one)));
    }
    bool ok = _mm256_movemask_pd(big) == 0;
    for (; i < n; ++i) {
        if (!(fabs(v[i]) < IN_MAX - 1e-6)) return false;
        q[i] = (int)rint(v[i] * IN_ONE);
    }
    return ok;
}

__attribute__((target("avx2"))) void unpack_host(const int* q, double* v, int n) {
    const __m256d unit = _mm256_set1_pd(1.0 / OUT_ONE);
    int i = 0;
    if (((size_t)v & 31) == 0)
        for (; i + 4 <= n; i += 4)
            _mm256_stream_pd(v + i, _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_loadu_si128((const __m128i*)(q + i))), unit));
    for (; i < n; ++i) v[i] = q[i] * (1.0 / OUT_ONE);
    _mm_sfence();
}

// Copy rows of a matrix. Returns the largest squared length of a row (NaN or inf if some value is).
__attribute__((target("avx2,fma"))) double copy_norm(const double* from, double* to, int rows, int D) {
    double most = 0;
    for (int r = 0; r < rows; ++r, from += D, to += D) {
        __m256d a = _mm256_setzero_pd(), b = a;
        int d = 0;
        for (; d + 8 <= D; d += 8) {
            __m256d x = _mm256_loadu_pd(from + d), y = _mm256_loadu_pd(from + d + 4);
            _mm256_storeu_pd(to + d, x); _mm256_storeu_pd(to + d + 4, y);
            a = _mm256_fmadd_pd(x, x, a); b = _mm256_fmadd_pd(y, y, b);
        }
        double t[4], sum = 0;
        _mm256_storeu_pd(t, _mm256_add_pd(a, b));
        for (double v : t) sum += v;
        for (; d < D; ++d) { to[d] = from[d]; sum += from[d] * from[d]; }
        if (!(sum <= most)) most = sum;
        if (most != most) most = INFINITY;
    }
    return most;
}

// Frobenius norm of M M^T.
__attribute__((target("avx2,fma"))) double gram_norm(const double* M, int D) {
    double total = 0;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j <= i; ++j) {
            const double *x = M + (size_t)i * D, *y = M + (size_t)j * D;
            __m256d a = _mm256_setzero_pd(), b = a;
            int d = 0;
            for (; d + 8 <= D; d += 8) {
                a = _mm256_fmadd_pd(_mm256_loadu_pd(x + d), _mm256_loadu_pd(y + d), a);
                b = _mm256_fmadd_pd(_mm256_loadu_pd(x + d + 4), _mm256_loadu_pd(y + d + 4), b);
            }
            double t[4], sum = 0;
            _mm256_storeu_pd(t, _mm256_add_pd(a, b));
            for (double v : t) sum += v;
            for (; d < D; ++d) sum += x[d] * y[d];
            total += (i == j ? 1 : 2) * sum * sum;
        }
    return sqrt(total);
}
