#pragma once

// Host staging uses floats for smaller fields. Large fields use a signed
// fixed-point input and a 1/6/17 floating-point output in three bytes.
// Keep zero as an explicit code. Normal exponents start at -24.
constexpr int compact_bias = (127 - 24) << 23;
constexpr int compact_limit = (127 - 24 + 64) << 23;
constexpr unsigned compact_sign = 1u << 23;
constexpr unsigned compact_mask = compact_sign - 1;
constexpr int input_scale = 1 << 22;

// remaining bounds prefetch across subsequent slices in the same input.
bool pack_grid(const double* input, unsigned char* buffer, int count, bool use24,
               bool cached = false, int remaining = 0);
// On a rejected ring slot, allow one exact value in a reserved signed word.
bool pack_exception(const double* input, unsigned char* buffer, int count,
                    double maximum, double& value);
void expand_grid(const unsigned char* buffer, double* output, int count, bool use24);

// Signed fixed point with half-unit error at most 2^-29.
// The GPU rejects magnitudes of eight, including the overflow sentinel.
constexpr int feature_scale = 1 << 28;
bool pack_features(const double* input, int* packed, int count, bool cached = false, int remaining = 0);

// Use the original score, normalization and summation order for a small
// set of repeated feature rows. Return false to run general attention.
bool ordered_energies(const double* p, const double* m, double* energy, int n, int d);
