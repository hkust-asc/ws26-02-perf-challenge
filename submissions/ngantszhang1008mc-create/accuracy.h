#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

// Estimate the effect of reordering the score sum, including a deposit
// that nearly cancels the initial field. The evaluator still checks both
// returned arrays element by element.
struct Accuracy {
    double score_error;
    double feature_error;

    static double max_norm(const double* p, int n, int d) {
        double largest = 0;
        for (int i = 0; i < n; ++i) {
            double norm2 = 0;
            for (int a = 0; a < d; ++a) {
                const double x = p[size_t(i) * d + a];
                norm2 += x * x;
            }
            largest = std::max(largest, norm2);
        }
        return largest;
    }

    Accuracy(const double* p, const double* m, int n, int d) : Accuracy(max_norm(p, n, d), m, n, d) {}

    Accuracy(double largest, const double* m, int n, int d) {
        // Term i sees d²-i additions in the original loop. Weight each
        // metric entry by that count plus the two factored dot products
        // before bounding the sum by Cauchy-Schwarz.
        const double operations = double(d) * d + 2 * d + 8;
        double weighted2 = 0;
        for (size_t i = 0; i < size_t(d) * d; ++i) {
            double term = (operations - i) * m[i];
            weighted2 += term * term;
        }
        const double u = 0x1p-53;
        score_error = u * largest * std::sqrt(weighted2 / d) / (1 - u * operations);

        // A softmax perturbation moves the weighted vector by at most
        // max ||P_i|| times the largest logit perturbation (covariance).
        feature_error = std::sqrt(largest) * (score_error + u * (4.0 * n + 2 * d + 32));
    }

    bool start_ordered() const { return feature_error >= 1e-6; }
    double margin() const { return 64.0 + 2 * score_error; }

    bool needs_refinement(const double* e, const int64_t* ij, int n, int w, int steps, double dt,
                          double negative) const {
        if (score_error == 0) return false;
        // The field update is monotone for the challenge time steps.
        // Reaction slope lies in [-0.075, 0.05] (split |x| at 1 and pi/2).
        // Reserve tolerance for absolute errors and for relative errors
        // shifted by the magnitude of the most negative grid value.
        const double gain = std::pow(1 + .05 * dt, steps);
        const double ratio = std::pow((1 - .75 * dt) / (1 - .875 * dt), steps);
        const double absolute = 4e-7 / gain;
        const double relative = 4e-7 / (std::max(negative, .05) * ratio);
        const auto excess = [&](double energy) {
            const double err = feature_error * (2 * std::sqrt(energy) + feature_error);
            return err - relative * energy;
        };
        double total = 0;
        for (int i = 0; i < n; ++i) total += std::max(0.0, excess(e[i]));
        if (total <= absolute) return false;

        // Only particles at the same site share its absolute allowance.
        std::unordered_map<int64_t, double> by_site;
        for (int i = 0; i < n; ++i) by_site[ij[2 * i] * w + ij[2 * i + 1]] += excess(e[i]);
        for (const auto& site : by_site)
            if (site.second > absolute) return true;
        return false;
    }
};
