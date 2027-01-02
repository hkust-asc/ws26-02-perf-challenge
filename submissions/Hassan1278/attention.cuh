// Stage 1: particle energies |softmax(P M P^T / sqrt(D)) P|^2, computed in panels of queries.
#pragma once

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>

#include "common.cuh"

constexpr int kQueriesPerPanel = 4096;

// FP32 scores are used for many particles with moderate values. Everything else stays in FP64.
constexpr int kFp32MinParticles = 2048;
constexpr double kFp32ValueLimit = 8;

// Keys this close to the row maximum are scored again in FP64.
constexpr float kDominantRange = 4, kRelevantRange = 8;
constexpr int kMaxDominant = 512, kMaxRelevant = 64;

struct Maximum { __device__ double operator()(double a, double b) const { return fmax(a, b); } };
struct Sum { __device__ double operator()(double a, double b) const { return a + b; } };

// Combines one value per thread. Every thread receives the result.
template <class Op>
__device__ __forceinline__ double block_reduce(double *shared, double value, Op combine) {
    const int thread = threadIdx.x;
    shared[thread] = value;
    for (int half = kBlockSize / 2; half > 0; half /= 2) {
        __syncthreads();
        if (thread < half) shared[thread] = combine(shared[thread], shared[thread + half]);
    }
    __syncthreads();
    const double result = shared[0];
    __syncthreads();
    return result;
}

// One block per query: replaces its scores by exp(score - maximum) and stores their sum.
__global__ void softmax_fp64(double *scores, double *row_sums, int N) {
    __shared__ double shared[kBlockSize];
    double *row = scores + static_cast<size_t>(blockIdx.x) * N;

    double largest = row[0];
    for (int key = threadIdx.x; key < N; key += kBlockSize) largest = fmax(largest, row[key]);
    largest = block_reduce(shared, largest, Maximum());

    double sum = 0;
    for (int key = threadIdx.x; key < N; key += kBlockSize) {
        row[key] = exp(row[key] - largest);
        sum += row[key];
    }
    sum = block_reduce(shared, sum, Sum());
    if (threadIdx.x == 0) row_sums[blockIdx.x] = sum;
}

// The same for FP32 scores. A few keys near the maximum carry almost all of the weight, so the
// block collects them and computes their scores again in FP64.
__global__ void softmax_mixed(float *scores, double *row_sums, int N, int D, const double *keys, const double *queries) {
    struct Candidate { int key; float weight; };
    __shared__ Candidate candidates[kMaxDominant + kMaxRelevant];   // dominant keys first
    __shared__ int dominant_count, relevant_count;
    __shared__ double shared[kBlockSize];
    const int thread = threadIdx.x;
    float *row = scores + static_cast<size_t>(blockIdx.x) * N;

    float largest = row[0];
    for (int key = thread; key < N; key += kBlockSize) largest = fmaxf(largest, row[key]);
    if (thread == 0) dominant_count = relevant_count = 0;
    largest = static_cast<float>(block_reduce(shared, largest, Maximum()));

    double sum = 0;
    for (int key = thread; key < N; key += kBlockSize) {
        const float distance = row[key] - largest, weight = expf(distance);
        row[key] = weight;
        sum += weight;
        if (distance > -kDominantRange) {
            const int slot = atomicAdd(&dominant_count, 1);
            if (slot < kMaxDominant) candidates[slot] = {key, weight};
        } else if (distance > -kRelevantRange) {
            const int slot = atomicAdd(&relevant_count, 1);
            if (slot < kMaxRelevant) candidates[kMaxDominant + slot] = {key, weight};
        }
    }
    __syncthreads();

    // One warp computes one dot product. If the dominant keys overflow their list, many keys are
    // nearly equal and the whole row is searched. If only the relevant keys overflow, no single
    // one of them matters and they keep their FP32 weights.
    const double *query = queries + static_cast<size_t>(blockIdx.x) * D;
    const int warp = thread / 32, lane = thread % 32;
    const bool search_row = dominant_count > kMaxDominant;
    for (int list = 0; list < 2; list++) {
        const int count = list ? relevant_count : dominant_count;
        if (list && !search_row && count > kMaxRelevant) continue;
        const float lower = expf(list ? -kRelevantRange : -kDominantRange);
        const float upper = list ? expf(-kDominantRange) : 2.0f;
        for (int i = warp; i < (search_row ? N : count); i += kBlockSize / 32) {
            const Candidate candidate = search_row ? Candidate{i, row[i]} : candidates[list * kMaxDominant + i];
            if (search_row && !(candidate.weight > lower && candidate.weight <= upper)) continue;
            const double *key = keys + static_cast<size_t>(candidate.key) * D;
            double score = 0;
            for (int d = lane; d < D; d += 32) score += query[d] * key[d];
            for (int half = 16; half > 0; half /= 2) score += __shfl_down_sync(0xffffffffu, score, half);
            if (lane == 0) {
                const float weight = static_cast<float>(exp(score - static_cast<double>(largest)));
                row[candidate.key] = weight;
                sum += static_cast<double>(weight) - static_cast<double>(candidate.weight);
            }
        }
        __syncthreads();
    }

    sum = block_reduce(shared, sum, Sum());
    if (thread == 0) row_sums[blockIdx.x] = sum;
}

// Squared norm of each normalized weighted sum.
template <class T>
__global__ void squared_norms(const T *weighted, const double *row_sums, double *energy, int count, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double norm = 0;
    for (int d = 0; d < D; d++) {
        const double value = weighted[static_cast<size_t>(i) * D + d] / row_sums[i];
        norm += value * value;
    }
    energy[i] = norm;
}

// Device state of stage 1. The caller uploads `keys` (P) and `metric` (M). cuBLAS is column-major
// and NumPy row-major, so every matrix appears transposed in the calls below.
class Attention {
public:
    DeviceBuffer<double> keys, metric, energy;

    int initialize(cudaStream_t stream) {
        stream_ = stream;
        CHECK(cublasCreate(&blas_));
        CHECK(cublasSetStream(blas_, stream));
        return 0;
    }

    int reserve(int N, int D) {
        N_ = N;
        D_ = D;
        panel_ = std::min(N, kQueriesPerPanel);
        const size_t features = static_cast<size_t>(N) * D;
        CHECK(keys.reserve(features));
        CHECK(metric.reserve(static_cast<size_t>(D) * D));
        CHECK(energy.reserve(N));
        CHECK(queries_.reserve(features));
        CHECK(scores_.reserve(static_cast<size_t>(panel_) * N));
        CHECK(weighted_.reserve(static_cast<size_t>(panel_) * D));
        CHECK(row_sums_.reserve(panel_));
        return 0;
    }

    // Q = P M / sqrt(D), once for all panels.
    int project_queries(bool with_fp32_copy) {
        const double scale = 1.0 / sqrt(static_cast<double>(D_)), zero = 0;
        CHECK(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, D_, N_, D_, &scale, metric.data, D_, keys.data, D_,
                          &zero, queries_.data, D_));
        if (!with_fp32_copy) return 0;
        const size_t features = static_cast<size_t>(N_) * D_;
        CHECK(keys_fp32_.reserve(features));
        CHECK(queries_fp32_.reserve(features));
        cast_array<<<blocks_for(features), kBlockSize, 0, stream_>>>(keys.data, keys_fp32_.data, features);
        cast_array<<<blocks_for(features), kBlockSize, 0, stream_>>>(queries_.data, queries_fp32_.data, features);
        return 0;
    }

    int compute_energies(bool use_fp32) {
        for (int first = 0; first < N_; first += panel_) {
            const int count = std::min(panel_, N_ - first);
            CHECK(use_fp32 ? mixed_panel(first, count) : fp64_panel(first, count));
        }
        return 0;
    }

private:
    int fp64_panel(int first, int count) {
        const double one = 1, zero = 0;
        const double *queries = queries_.data + static_cast<size_t>(first) * D_;
        CHECK(cublasDgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, N_, count, D_, &one, keys.data, D_, queries, D_,
                          &zero, scores_.data, N_));
        softmax_fp64<<<count, kBlockSize, 0, stream_>>>(scores_.data, row_sums_.data, N_);
        CHECK(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, D_, count, N_, &one, keys.data, D_, scores_.data, N_,
                          &zero, weighted_.data, D_));
        squared_norms<<<blocks_for(count), kBlockSize, 0, stream_>>>(weighted_.data, row_sums_.data,
                                                                     energy.data + first, count, D_);
        return 0;
    }

    int mixed_panel(int first, int count) {
        const float one = 1, zero = 0;
        const size_t offset = static_cast<size_t>(first) * D_;
        float *scores = reinterpret_cast<float *>(scores_.data);       // the FP64 buffers are large enough
        float *weighted = reinterpret_cast<float *>(weighted_.data);
        CHECK(cublasSgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, N_, count, D_, &one, keys_fp32_.data, D_,
                          queries_fp32_.data + offset, D_, &zero, scores, N_));
        softmax_mixed<<<count, kBlockSize, 0, stream_>>>(scores, row_sums_.data, N_, D_, keys.data,
                                                         queries_.data + offset);
        CHECK(cublasSgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_N, D_, count, N_, &one, keys_fp32_.data, D_, scores, N_,
                          &zero, weighted, D_));
        squared_norms<<<blocks_for(count), kBlockSize, 0, stream_>>>(weighted, row_sums_.data,
                                                                     energy.data + first, count, D_);
        return 0;
    }

    cublasHandle_t blas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    int N_ = 0, D_ = 0, panel_ = 0;
    DeviceBuffer<double> queries_, scores_, weighted_, row_sums_;
    DeviceBuffer<float> keys_fp32_, queries_fp32_;
};
