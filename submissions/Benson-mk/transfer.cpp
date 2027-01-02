#include "transfer.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>

namespace {

// Each vector iteration reads two cache lines. Request the upcoming
// one-use doubles without competing with cached upload slots for L3.
// On cached uploads, end includes subsequent slots in the same array.
inline void prefetch_input(const double* input, int i, int end, int ahead = 96) {
    if (end - i >= ahead + 16) {
        __builtin_prefetch(input + i + ahead, 0, 0);
        __builtin_prefetch(input + i + ahead + 8, 0, 0);
    }
}

// Exclude the half-unit that could round to +2 in signed fixed point.
constexpr double input_limit = 2.0 - 0.5 / input_scale;

bool pack_one(double value, unsigned char* out) {
    if (!(std::abs(value) < input_limit)) return false;
    int scaled = int(std::nearbyint(value * input_scale));
    // A directed rounding mode could still produce the reserved word.
    if (std::abs(scaled) >= 2 * input_scale) return false;
    std::memcpy(out, &scaled, 3);
    return true;
}

double unpack_one(const unsigned char* in) {
    unsigned code = 0;
    std::memcpy(&code, in, 3);
    unsigned magnitude = code & compact_mask;
    if (!magnitude) return 0.0;
    unsigned bits = ((magnitude << 6) + compact_bias) | ((code & compact_sign) << 8);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

}  // namespace

bool pack_grid(const double* input, unsigned char* buffer, int count, bool use24, bool cached, int remaining) {
    if (!use24) {
        auto* packed = reinterpret_cast<float*>(buffer);
        double peak = 0;
        #pragma omp parallel for simd num_threads(4) reduction(max:peak)
        for (int i = 0; i < count; ++i) {
            peak = std::max(peak, std::abs(input[i]));
            packed[i] = float(input[i]);
        }
        return peak <= 2.0;
    }

    // Align the first streaming store. Advancing one element moves three
    // bytes, so five times the starting offset cancels it modulo sixteen.
    int first = std::min(count, int(5 * uintptr_t(buffer) % 16));
    int end = count - (count-first) % 16;
    for (int i = 0; i < first; ++i)
        if (!pack_one(input[i], buffer+3*i)) return false;

    // Rotate each 12-byte group into position during the shuffle so
    // three word blends suffice to fill the three output vectors.
    const __m128i keep[4] = {
        _mm_setr_epi8(0,1,2,4,5,6,8,9,10,12,13,14,-1,-1,-1,-1),
        _mm_setr_epi8(5,6,8,9,10,12,13,14,-1,-1,-1,-1,0,1,2,4),
        _mm_setr_epi8(10,12,13,14,-1,-1,-1,-1,0,1,2,4,5,6,8,9),
        _mm_setr_epi8(-1,-1,-1,-1,0,1,2,4,5,6,8,9,10,12,13,14)
    };
    auto convert = [&](int start, int stop) {
        __m128i peaks[4] = {};
        for (int i = start; i < stop; i += 16) {
            if (cached) prefetch_input(input, i, remaining);
            __m128i group[4];
            #pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                __m256d x = _mm256_loadu_pd(input+i+4*j);
                __m256d scaled = _mm256_mul_pd(x, _mm256_set1_pd(input_scale));
                __m128i packed = _mm256_cvtpd_epi32(scaled);
                peaks[j] = _mm_max_epu32(peaks[j], _mm_abs_epi32(packed));
                group[j] = _mm_shuffle_epi8(packed, keep[j]);
            }
            // Join four 12-byte groups into three aligned 16-byte stores.
            auto* out = reinterpret_cast<__m128i*>(buffer+3*i);
            __m128i a = _mm_blend_epi32(group[0], group[1], 0b1000);
            __m128i b = _mm_blend_epi32(group[1], group[2], 0b1100);
            __m128i c = _mm_blend_epi32(group[2], group[3], 0b1110);
            if (cached) {
                _mm_store_si128(out, a);
                _mm_store_si128(out+1, b);
                _mm_store_si128(out+2, c);
            } else {
                _mm_stream_si128(out, a);
                _mm_stream_si128(out+1, b);
                _mm_stream_si128(out+2, c);
            }
        }
        if (!cached) _mm_sfence();
        // Reject magnitudes >= 2^23. Unsigned maxima also catch the
        // INT_MIN result of an invalid or overflowing conversion.
        for (auto peak : peaks)
            if (!_mm_testz_si128(peak, _mm_set1_epi32(-8388608))) return false;
        return true;
    };
    int invalid = 0;
    if (omp_in_parallel()) {
        invalid = !convert(first, end);
    } else {
        #pragma omp parallel num_threads(4) reduction(|:invalid)
        {
            int worker = omp_get_thread_num();
            int team = omp_get_num_threads();
            int groups = (end - first) / 16;
            int start = first + (groups * worker / team) * 16;
            int stop = first + (groups * (worker + 1) / team) * 16;
            invalid |= !convert(start, stop);
        }
    }
    for (int i = end; i < count; ++i)
        if (!pack_one(input[i], buffer+3*i)) return false;
    return !invalid;
}

bool pack_exception(const double* input, unsigned char* buffer, int count,
                    double maximum, double& value) {
    if (std::fegetround() != FE_TONEAREST || _MM_GET_ROUNDING_MODE() != _MM_ROUND_NEAREST)
        return false;
    bool found = false;
    for (int i = 0; i < count; ++i) {
        auto* bytes = buffer + 3*i;
        if (pack_one(input[i], bytes)) continue;
        if (found || !(input[i] >= -2. && input[i] <= maximum)) return false;
        found = true;
        value = input[i];
        // Ordinary magnitudes are strictly below 2^23, so this code is free.
        bytes[0] = bytes[1] = 0;
        bytes[2] = 0x80;
    }
    return found;
}

void expand_grid(const unsigned char* buffer, double* output, int count, bool use24) {
    if (!use24) {
        const auto* packed = reinterpret_cast<const float*>(buffer);
        #pragma omp parallel for simd num_threads(4)
        for (int i = 0; i < count; ++i) output[i] = packed[i];
        return;
    }

    // Use unaligned 16-byte loads for each 12-byte group. Leave enough bytes
    // for the last load, then decode the remaining elements individually.
    int first = std::min(count, int((-uintptr_t(output) / sizeof(double)) % 4));
    int end = first + std::max(0, (count-first-2)/4) * 4;
    const __m128i expand = _mm_setr_epi8(0,1,2,-1, 3,4,5,-1, 6,7,8,-1, 9,10,11,-1);
    #pragma omp parallel if(!omp_in_parallel()) num_threads(4)
    {
        #pragma omp for schedule(static) nowait
        for (int i = first; i < end; i += 4) {
            __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buffer+3*i));
            __m128i code = _mm_shuffle_epi8(bytes, expand);
            __m128i sign = _mm_slli_epi32(_mm_and_si128(code, _mm_set1_epi32(compact_sign)), 8);
            __m128i mag = _mm_and_si128(code, _mm_set1_epi32(compact_mask));
            __m128i bits = _mm_add_epi32(_mm_slli_epi32(mag, 6), _mm_set1_epi32(compact_bias));
            bits = _mm_andnot_si128(_mm_cmpeq_epi32(mag, _mm_setzero_si128()), bits);
            __m128 values = _mm_castsi128_ps(_mm_or_si128(bits, sign));
            _mm256_stream_pd(output+i, _mm256_cvtps_pd(values));
        }
        _mm_sfence();
    }
    for (int i = 0; i < first; ++i) output[i] = unpack_one(buffer+3*i);
    for (int i = end; i < count; ++i) output[i] = unpack_one(buffer+3*i);
}

static inline __m128i feature_digits(const double* values) {
    return _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_loadu_pd(values), _mm256_set1_pd(feature_scale)));
}

// Keep the cached producer loop independent of the OpenMP capture.
// All packed slices start on 16-byte boundaries.
bool pack_features(const double* input, int* packed, int count, bool cached, int remaining) {
    int end = count / 16 * 16;
    if (cached) {
        // The signed conversion returns INT_MIN on overflow. A true
        // negative eight must go through the same precise path.
        __m128i minima[4] = {};
        for (int i = 0; i < end; i += 16) {
            prefetch_input(input, i, remaining);
            #pragma GCC unroll 4
            for (int k = 0; k < 4; ++k) {
                __m128i digits = feature_digits(input + i + 4*k);
                minima[k] = _mm_min_epi32(minima[k], digits);
                _mm_store_si128(reinterpret_cast<__m128i*>(packed + i + 4*k), digits);
            }
        }
        __m128i lo = _mm_min_epi32(minima[0], minima[1]);
        __m128i hi = _mm_min_epi32(minima[2], minima[3]);
        __m128i overflow = _mm_cmpeq_epi32(_mm_min_epi32(lo, hi), _mm_set1_epi32(INT32_MIN));
        if (_mm_movemask_epi8(overflow)) return false;
    } else {
        #pragma omp parallel num_threads(4)
        {
            #pragma omp for schedule(static) nowait
            for (int i = 0; i < end; i += 4) {
                _mm_stream_si128(reinterpret_cast<__m128i*>(packed + i), feature_digits(input + i));
            }
            _mm_sfence();
        }
    }
    for (int i = end; i < count; ++i) {
        packed[i] = _mm_cvtsd_si32(_mm_set_sd(input[i] * feature_scale));
        if (cached && packed[i] == INT32_MIN) return false;
    }
    return true;
}

constexpr int max_rows = 4;
constexpr int max_features = 128;

// A sparse metric can leave queries identical even when the keys and
// pooled values differ. Preserve the reference order for every key.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
[[gnu::noinline]] static bool sparse_energies(const double* p, const double* m,
                                            double* energy, int n, int d,
                                            unsigned char* labels) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
    constexpr int max_terms = 32;
    int positions[max_terms], active[max_terms];
    int terms = 0, columns = 0;
    for (int a = 0; a < d; ++a) {
        for (int b = 0; b < d; ++b) {
            int index = a*d + b;
            if (m[index] == 0.) continue;
            if (terms == max_terms) return false;
            positions[terms++] = index;
            if (!columns || active[columns-1] != a) active[columns++] = a;
        }
    }

    const double* queries[max_rows];
    int count = 0;
    for (int j = 0; j < n; ++j) {
        const double* row = p + j*d;
        int k = 0;
        for (; k < count; ++k) {
            int c = 0;
            while (c < columns && std::memcmp(row + active[c], queries[k] + active[c],
                                              sizeof(double)) == 0) ++c;
            if (c == columns) break;
        }
        if (k == count) {
            if (count == max_rows) return false;
            queries[count++] = row;
        }
        labels[j] = k;
    }

    // The energy array is scratch until all representative norms are ready.
    double* scores = energy;
    double scale = std::sqrt(double(d));
    double result[max_rows];
    for (int k = 0; k < count; ++k) {
        std::fill_n(scores, n, 0.);
        for (int t = 0; t < terms; ++t) {
            int index = positions[t];
            int b = index % d;
            double factor = queries[k][index / d] * m[index];
            #pragma omp simd
            for (int j = 0; j < n; ++j) scores[j] += factor * p[j*d + b];
        }
        for (int j = 0; j < n; ++j) scores[j] /= scale;
        double largest = *std::max_element(scores, scores + n);
        double total = 0.;
        for (int j = 0; j < n; ++j) {
            scores[j] = std::exp(scores[j] - largest);
            total += scores[j];
        }
        double pooled[max_features] = {};
        for (int j = 0; j < n; ++j) {
            double weight = scores[j] / total;
            #pragma omp simd
            for (int b = 0; b < d; ++b) pooled[b] += weight * p[j*d + b];
        }
        double norm = 0.;
        for (int b = 0; b < d; ++b) norm += pooled[b] * pooled[b];
        if (!std::isfinite(norm)) return false;
        result[k] = norm;
    }
    for (int j = 0; j < n; ++j) energy[j] = result[labels[j]];
    return true;
}

// The scalar reference rounds each multiplication before accumulating it.
// Shared keys reuse their score, never their multiplicity in a reduction.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
bool ordered_energies(const double* p, const double* m, double* energy, int n, int d) {
#if defined(__clang__)
    #pragma clang fp contract(off)
#endif
    constexpr int max_particles = 4096;
    if (n < 64 || n > max_particles || d < 1 || d > max_features || n*d > 262144)
        return false;

    const double* rows[max_rows];
    unsigned char labels[max_particles];
    int count = 0;
    for (int j = 0; j < n; ++j) {
        const double* row = p + j*d;
        int k = 0;
        while (k < count && std::memcmp(rows[k], row, d*sizeof(double)) != 0) ++k;
        if (k == count) {
            if (count == max_rows) return sparse_energies(p, m, energy, n, d, labels);
            rows[count++] = row;
        }
        labels[j] = k;
    }

    // Advance up to four independent scalar scores in lockstep.
    // Inactive key columns are zero and stay out of the normalization.
    double columns[max_features][max_rows] = {};
    for (int b = 0; b < d; ++b)
        for (int k = 0; k < count; ++k) columns[b][k] = rows[k][b];
    double scale = std::sqrt(double(d));
    double result[max_rows];
    for (int i = 0; i < count; ++i) {
        double weights[max_rows] = {};
        for (int a = 0; a < d; ++a) {
            for (int b = 0; b < d; ++b) {
                double coefficient = m[a*d+b];
                if (coefficient == 0.) continue;
                double term = rows[i][a] * coefficient;
                #pragma omp simd
                for (int j = 0; j < max_rows; ++j) weights[j] += term * columns[b][j];
            }
        }
        for (int j = 0; j < count; ++j) weights[j] /= scale;
        double largest = *std::max_element(weights, weights + count);
        for (int j = 0; j < count; ++j) weights[j] = std::exp(weights[j] - largest);
        double total = 0.;
        for (int j = 0; j < n; ++j) total += weights[labels[j]];

        double terms[max_rows][max_features];
        for (int k = 0; k < count; ++k) {
            double weight = weights[k] / total;
            #pragma omp simd
            for (int b = 0; b < d; ++b) terms[k][b] = weight * rows[k][b];
        }
        // Only independent columns run in parallel. Keep every occurrence
        // of a key, including those between two cancelling contributions.
        double pooled[max_features] = {};
        for (int j = 0; j < n; ++j) {
            const double* term = terms[labels[j]];
            #pragma omp simd
            for (int b = 0; b < d; ++b) pooled[b] += term[b];
        }
        double norm = 0.;
        for (int b = 0; b < d; ++b) norm += pooled[b] * pooled[b];
        if (!std::isfinite(norm)) return false;
        result[i] = norm;
    }
    for (int i = 0; i < n; ++i) energy[i] = result[labels[i]];
    return true;
}
