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
    const double* src,
    float* dst,
    size_t n,
    double* out_max_abs,
    int* out_all_finite);

void host_f32_to_f64(
    const float* src,
    double* dst,
    size_t n,
    bool use_nt);

void host_f64_to_int24_scan(
    const double* src,
    uint8_t* dst3,
    size_t n,
    double* out_max_abs,
    int* out_all_finite);

void host_c20_to_f64(
    const uint8_t* src_buf,
    double* dst,
    size_t n,
    bool use_nt);

void host_pack_p_i32_scan(
    const double* P,
    int32_t* dst_q,
    double* dst_scale,
    int rows,
    int D,
    double* out_max_abs,
    int* out_all_finite);


void host_pack_p_i31_scan(
    const double* P,
    int32_t* dst_q,
    double* dst_scale,
    int rows,
    int D,
    double* out_max_abs,
    double* out_max_rnorm,
    double* out_max_ep,
    int* out_all_finite);

double host_m_norm_fast_ub(const double* M, int D);
double host_m_norm_gram_ub(const double* M, int D, bool use_g2 = true);

void host_prefault_omp(double* dst, size_t n);

void host_memcpy_omp(
    void* dst,
    const void* src,
    size_t bytes);

void host_stream_copy(void* dst, const void* src, size_t bytes, int mode);

void host_scatter_add_cpu(
    double* grid,
    const double* energy,
    const int64_t* coords,
    int N,
    int W);
