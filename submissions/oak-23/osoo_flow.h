#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {
int osoo_init();
int osoo_solve(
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

// Persistent lock-free 4-vCPU spin-worker team lifecycle.
using OsooWorkerInitFn = void (*)(void* user);
using OsooEventReadyFn = int (*)(void* ev_handle);  // returns 1 if ready, 0 if not ready, <0 on error

struct OsooD2HJob {
    const void* src;
    double* dst;
    size_t n_elems;
    void* ev_handle;
    uint8_t is_f32;
    uint8_t use_nt;
    uint8_t slot;
};

void osoo_pool_init(OsooWorkerInitFn worker_init_fn, void* init_ctx, OsooEventReadyFn ev_ready_fn);
int osoo_pool_num_threads();
void osoo_pool_begin_solve();
void osoo_pool_end_solve();

// Asynchronous lock-free D2H decode ring driven by dedicated background pool workers
// (full-duplex H2D || GPU || D2H decode without mutex/condvar syscalls on the hot path).
void osoo_d2h_reset();
int osoo_d2h_acquire_slot(int slot);
int osoo_d2h_push(const OsooD2HJob& job);
int osoo_d2h_drain();
void osoo_d2h_abort();
bool osoo_d2h_has_error();
uint64_t osoo_d2h_pending_count();

// Fast host scans, reductions, codecs, and memory transfers (AVX2 + persistent spin-pool).
void osoo_scan_matrix_f64(
    const double* src,
    size_t n,
    double* out_max_abs,
    int* out_all_finite);

// Closed-form exact O(N*D) energy for M == 0 (all rows equal ||mean(P)||_2^2).
void osoo_mean_p_energy_f64(
    const double* P,
    int N,
    int D,
    double* out_energy_val,
    double* out_max_abs_p,
    int* out_all_finite);

void osoo_encode_f64_to_i24_scan(
    const double* src,
    uint8_t* dst3,
    size_t n,
    double* out_max_abs,
    int* out_all_finite,
    int nt_mode);

void osoo_encode_f64_to_f32_scan(
    const double* src,
    float* dst,
    size_t n,
    double* out_max_abs,
    int* out_all_finite);

void osoo_decode_c20_to_f64(
    const uint8_t* src_buf,
    double* dst,
    size_t n,
    bool use_nt);

void osoo_decode_f32_to_f64(
    const float* src,
    double* dst,
    size_t n,
    bool use_nt);

// Single-chunk direct decode (used inside D2H worker threads without nested pool dispatch).
void osoo_decode_c20_to_f64_serial(
    const uint8_t* src_buf,
    double* dst,
    size_t n,
    bool use_nt);

void osoo_decode_f32_to_f64_serial(
    const float* src,
    double* dst,
    size_t n,
    bool use_nt);

void osoo_stream_copy(
    void* dst,
    const void* src,
    size_t bytes,
    bool use_nt);

void osoo_scatter_add_cpu(
    double* grid,
    const double* energy,
    const int64_t* coords,
    int N,
    int W);
