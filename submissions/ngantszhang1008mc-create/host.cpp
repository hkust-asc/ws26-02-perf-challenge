#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <vector>
#include "flow_math.h"

#ifdef FLOW_CUDA
const char* run_gpu(const double*, const double*, const double*, const int64_t*,
                    int, int, int, int, int, double, double*, double*, double);
#elif defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

namespace {
// Reassociation can turn a near tie between large scores into a different
// softmax. Use the scalar reference order for high dynamic range inputs.
// By Cauchy-Schwarz, |score| <= max ||P_i||^2 * ||M||_F / sqrt(d).
double refinement_margin(const double* p, const double* m, int n, int d) {
    double largest = 0, metric2 = 0;
    for (int i = 0; i < n; ++i) {
        double norm2 = 0;
        for (int a = 0; a < d; ++a) {
            double x = p[size_t(i) * d + a];
            norm2 += x * x;
        }
        largest = std::max(largest, norm2);
    }
    for (size_t i = 0; i < size_t(d) * d; ++i) metric2 += m[i] * m[i];
    const double bound = largest * std::sqrt(metric2 / d);
    // These are magnitude heuristics. A hot field alone does not affect scores.
    if (largest <= 1024.0 && bound <= 4096.0) return 0;
    // Allow for rounding on both the row maximum and the candidate score.
    // exp(-64) is below 2e-28 even before normalization.
    const double roundoff = 0x1p-52 * (double(d)*d + 2*d + 4) * bound;
    return 64.0 + 2.0 * roundoff;
}

#ifndef FLOW_CUDA
void ordered_energy(const double* p, const double* m, int n, int d, double* e) {
    std::vector<double> weights(n);
    const double scale = std::sqrt(double(d));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j)
            weights[j] = ordered_score(p + size_t(i)*d, p + size_t(j)*d, m, d, scale);
        double peak = *std::max_element(weights.begin(), weights.end()), sum = 0;
        for (double& value : weights) {
            value = std::exp(value - peak);
            sum += value;
        }
        for (double& value : weights) value /= sum;

        double energy = 0;
        for (int k = 0; k < d; ++k) {
            double u = 0;
            for (int j = 0; j < n; ++j) u += weights[j] * p[j*d+k];
            energy += u * u;
        }
        e[i] = energy;
    }
}

// Local CPU build. Keep the same row-major products as in the CUDA version.
void blas_energy(const double* p, const double* m, int n, int d, double* e) {
    const int rows = std::min(n, 512);
    std::vector<double> q(size_t(rows)*d), s(size_t(rows)*n), u(size_t(rows)*d);
    for (int off = 0; off < n; off += rows) {
        const int r = std::min(n - off, rows);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r, d, d, 1.0,
                    p + size_t(off)*d, d, m, d, 0.0, q.data(), d);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, r, n, d, 1.0 / std::sqrt(d),
                    q.data(), d, p, d, 0.0, s.data(), n);
        for (int i = 0; i < r; ++i) {
            double* a = s.data() + size_t(i)*n;
            const double peak = *std::max_element(a, a+n);
            double sum = 0;
            for (int j = 0; j < n; ++j) sum += a[j] = std::exp(a[j]-peak);
            for (int j = 0; j < n; ++j) a[j] /= sum;
        }
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, r, d, n, 1.0,
                    s.data(), n, p, d, 0.0, u.data(), d);
        for (int i = 0; i < r; ++i) {
            double energy = 0;
            for (int a = 0; a < d; ++a) energy += u[i*d+a] * u[i*d+a];
            e[off+i] = energy;
        }
    }
}

void host_field(const double* grid, const int64_t* coords, const double* energy,
                int n, int h, int w, int steps, double dt, double* out) {
    const size_t count = size_t(h) * w;
    if (dt == 0) steps = 0;
    std::vector<double> tmp(steps ? count : 0);
    double* cur = steps % 2 ? tmp.data() : out;
    double* dst = steps % 2 ? out : tmp.data();
    std::memcpy(cur, grid, count * sizeof(double));
    for (int i = 0; i < n; ++i)
        cur[coords[2*i] * w + coords[2*i+1]] += energy[i];
    for (int t = 0; t < steps; ++t) {
        for (int r = 0; r < h; ++r) {
            const double* row = cur + size_t(r) * w;
            const double* top = cur + size_t(r == 0 ? h-1 : r-1) * w;
            const double* bot = cur + size_t(r+1 == h ? 0 : r+1) * w;
            for (int x = 0; x < w; ++x)
                dst[size_t(r)*w + x] = advance(row[x], top[x], bot[x],
                    row[x == 0 ? w-1 : x-1], row[x+1 == w ? 0 : x+1], dt);
        }
        std::swap(cur, dst);
    }
}
#endif
}  // namespace

extern "C" const char* flow(const double* p, const double* m, const double* grid,
                            const int64_t* coords, int n, int d, int h, int w,
                            int steps, double dt, double* out, double* energy) {
    try {
        const double margin = refinement_margin(p, m, n, d);
#ifdef FLOW_CUDA
        return run_gpu(p, m, grid, coords, n, d, h, w, steps, dt, out, energy, margin);
#else
        if (margin > 0) ordered_energy(p, m, n, d, energy);
        else blas_energy(p, m, n, d, energy);
        host_field(grid, coords, energy, n, h, w, steps, dt, out);
        return nullptr;
#endif
    } catch (const std::exception&) {
        return "LegacyFlow host allocation failed";
    }
}
