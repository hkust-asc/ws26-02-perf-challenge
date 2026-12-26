#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {
int lf_init();
int lf_solve(
    const double* P,
    const double* M,
    const double* grid,
    const int64_t* coords,
    int N,
    int D,
    int H,
    int W,
    int steps,
    double dt,
    double* out_grid,
    double* out_energy);
}

void host_f64_to_f32_scan(
    const double* __restrict__ src,
    float* __restrict__ dst,
    size_t n,
    double* __restrict__ out_max_abs,
    int* __restrict__ out_all_finite,
    bool use_nt = false);

void host_f32_to_f64(
    const float* __restrict__ src,
    double* __restrict__ dst,
    size_t n,
    bool use_nt);

void host_f64_to_int24_scan(
    const double* __restrict__ src,
    uint8_t* __restrict__ dst3,
    size_t n,
    double* __restrict__ out_max_abs,
    int* __restrict__ out_all_finite);

void host_c20_to_f64(
    const uint8_t* __restrict__ src_buf,
    double* __restrict__ dst,
    size_t n,
    bool use_nt);

void host_memcpy_omp(
    void* __restrict__ dst,
    const void* __restrict__ src,
    size_t bytes);

void host_stream_copy(void* __restrict__ dst, const void* __restrict__ src, size_t bytes, int mode);

void host_scatter_add_cpu(
    double* __restrict__ grid,
    const double* __restrict__ energy,
    const int64_t* __restrict__ coords,
    int N,
    int W);
