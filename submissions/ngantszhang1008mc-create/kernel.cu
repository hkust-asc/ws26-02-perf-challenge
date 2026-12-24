#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdint>
#include <utility>
#include "flow_math.h"
#include "accuracy.h"
#include "compact.h"

void expand_output(const unsigned char*, double*, int);

#include "upload_queue.h"
bool pack_features(const double*, unsigned char*, int);

extern "C" void* allocate_host(size_t bytes) {
    void* p = nullptr;
    if (cudaMallocHost(&p, bytes) == cudaSuccess) return p;
    cudaGetLastError();
    return nullptr;
}
extern "C" void free_host(void* p) {
    cudaFreeHost(p);
}

namespace {
constexpr unsigned full = 0xffffffffu;

template <bool Max> __device__ __forceinline__ double warp_reduce(double x) {
#pragma unroll
    for (int lane = 16; lane; lane /= 2) {
        double y = __shfl_xor_sync(full, x, lane);
        x = Max ? fmax(x, y) : x + y;
    }
    return x;
}

// All warps read the same small array of partial reductions. The max and
// sum use distinct arrays so a fast warp cannot overwrite another's input.
template <bool Max> __device__ __forceinline__ double block_reduce(double x, double* partial) {
    int lane = threadIdx.x % 32;
    x = warp_reduce<Max>(x);
    if (lane == 0) partial[threadIdx.x / 32] = x;
    __syncthreads();
    x = lane < blockDim.x / 32 ? partial[lane] : (Max ? -CUDART_INF : 0.0);
    return warp_reduce<Max>(x);
}

// Restore the reference order for significant weights when large products
// make score cancellation a risk. The reduction synchronizes all reads
// before the block overwrites any part of the row.
__global__ void refine(double* scores, const double* p, const double* m, int offset, int n, int d,
                       double root_d, double margin) {
    __shared__ double partial[32];
    double* row = scores + size_t(blockIdx.x) * n;
    const double* pi = p + size_t(offset + blockIdx.x) * d;
    double peak = -CUDART_INF;
    for (int j = threadIdx.x; j < n; j += blockDim.x) peak = fmax(peak, row[j]);
    const double threshold = block_reduce<true>(peak, partial) - margin;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        if (row[j] >= threshold) row[j] = ordered_score(pi, p + size_t(j) * d, m, d, root_d);
}

// Each block owns one contiguous row. Keep the row in registers when it
// fits. Very long rows use the same reductions with a streaming pass.
template <int Items> __global__ void softmax(double* scores, int n) {
    __shared__ double peaks[32], sums[32];
    double* row = scores + size_t(blockIdx.x) * n;
    double v[Items ? Items : 1];
    double peak = -CUDART_INF, sum = 0;
    int tid = threadIdx.x;
    if constexpr (Items) {
#pragma unroll
        for (int k = 0; k < Items; ++k) {
            int j = tid + k * blockDim.x;
            v[k] = j < n ? row[j] : -CUDART_INF;
            peak = fmax(peak, v[k]);
        }
    } else {
        for (int j = tid; j < n; j += blockDim.x) peak = fmax(peak, row[j]);
    }
    peak = block_reduce<true>(peak, peaks);
    if constexpr (Items) {
#pragma unroll
        for (int k = 0; k < Items; ++k) {
            v[k] = exp(v[k] - peak);
            sum += v[k];
        }
    } else {
        for (int j = tid; j < n; j += blockDim.x) {
            const double a = exp(row[j] - peak);
            row[j] = a;
            sum += a;
        }
    }
    const double inv = 1.0 / block_reduce<false>(sum, sums);
    if constexpr (Items) {
#pragma unroll
        for (int k = 0; k < Items; ++k) {
            int j = tid + k * blockDim.x;
            if (j < n) row[j] = v[k] * inv;
        }
    } else {
        for (int j = tid; j < n; j += blockDim.x) row[j] *= inv;
    }
}

void check(cudaError_t status);

void normalize_rows(double* scores, int rows, int n, cudaStream_t stream) {
    if (n <= 1024)
        softmax<4><<<rows, 256, 0, stream>>>(scores, n);
    else if (n <= 4096)
        softmax<16><<<rows, 256, 0, stream>>>(scores, n);
    else if (n <= 8192)
        softmax<16><<<rows, 512, 0, stream>>>(scores, n);
    else
        softmax<0><<<rows, 256, 0, stream>>>(scores, n);
    check(cudaGetLastError());
}

__global__ void energy_norm(const double* u, double* energy, int n, int d) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= n) return;
    int lane = threadIdx.x % 32;
    double sum = 0;
    for (int j = lane; j < d; j += 32) {
        double x = u[size_t(row) * d + j];
        sum += x * x;
    }
    sum = warp_reduce<false>(sum);
    if (!lane) energy[row] = sum;
}

__global__ void negative_bound(const double* field, size_t size, double* bounds) {
    __shared__ double partial[32];
    double x = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x)
        x = fmax(x, -field[i]);
    x = block_reduce<true>(x, partial);
    if (!threadIdx.x) bounds[blockIdx.x] = x;
}

__global__ void deposit(double* grid, const int64_t* coords, const double* energy, int n, int w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(grid + coords[2 * i] * w + coords[2 * i + 1], energy[i]);
}

__device__ __forceinline__ int wrap(int i, int size) {
    if (i < 0) return i + size; // Only -1 or -2, except on a singleton axis.
    return i < size ? i : i % size;
}

// One warp owns a strip. A t-cell halo lets it perform t Jacobi steps
// before writing any results. Lanes in the halo must join every shuffle.
// Each iteration reads the old row before overwriting it.
template <int T, int Rows>
__global__ void stencil(const double* __restrict__ src, double* __restrict__ dst, int h, int w, double dt) {
    constexpr int width = 32 - 2 * T;
    int lane = threadIdx.x % 32;
    int y = (blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32) * Rows;
    if (y >= h) return;
    int x = int(blockIdx.x) * width + lane - T;
    int col = w == 1 ? 0 : wrap(x, w);
    int row = h == 1 ? 0 : wrap(y - T, h);
    double cells[Rows + 2 * T];
#pragma unroll
    for (int j = 0; j < Rows + 2 * T; ++j) {
        cells[j] = src[size_t(row) * w + col];
        if (++row == h) row = 0;
    }
#pragma unroll
    for (int t = T; t > 0; --t) {
#pragma unroll
        for (int j = 0; j < Rows + 2 * t - 2; ++j) {
            double c = cells[j + 1];
            double left = __shfl_up_sync(full, c, 1);
            double right = __shfl_down_sync(full, c, 1);
            cells[j] = advance(c, cells[j], cells[j + 2], left, right, dt);
        }
    }
    if (lane >= T && lane < 32 - T && x < w) {
#pragma unroll
        for (int j = 0; j < Rows; ++j)
            if (y + j < h) dst[size_t(y + j) * w + x] = cells[j];
    }
}

template <int T>
void launch_stencil(const double* src, double* dst, int h, int w, double dt, cudaStream_t stream) {
    constexpr int rows = 8, warps = 4, width = 32 - 2 * T;
    dim3 blocks((w + width - 1) / width, (h + rows * warps - 1) / (rows * warps));
    stencil<T, rows><<<blocks, 32 * warps, 0, stream>>>(src, dst, h, w, dt);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw cudaGetErrorString(status);
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw cublasGetStatusString(status);
}

template <class T = double> struct Buffer {
    T* ptr = nullptr;
    size_t capacity = 0;
    ~Buffer() {
        if (ptr) cudaFree(ptr);
    }
    T* reserve(size_t count) {
        if (count > capacity) {
            if (ptr) check(cudaFree(ptr));
            ptr = nullptr;
            capacity = 0;
            check(cudaMalloc(&ptr, count * sizeof(T)));
            capacity = count;
        }
        return ptr;
    }
};

// Reuse allocation capacity and library state only. All inputs and results
// are replaced on each call, including after a change of shape.
struct Workspace {
    cudaStream_t stream = nullptr, copy = nullptr;
    cublasHandle_t blas = nullptr;
    Buffer<> p, m, q, scores, u, energy, field, next, bounds;
    Buffer<int64_t> coords;
    Workspace() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        check(cublasCreate(&blas));
        check(cublasSetStream(blas, stream));
    }
    ~Workspace() {
        cublasDestroy(blas);
        cudaStreamDestroy(copy);
        cudaStreamDestroy(stream);
    }
};

#include "grid.cuh"
#include "attention.cuh"
#include "sites.cuh"
#include "pipeline.cuh"

void compute(Workspace& ws, const double* p, const double* m, const double* grid, const int64_t* coords,
             int n, int d, int h, int w, int steps, double dt, double* out, double* energy,
             const Accuracy& accuracy) {
    const size_t nd = size_t(n) * d, dd = size_t(d) * d, cells = size_t(h) * w;
    // Limit the quadratic temporary to ~1 GiB, tiling whole query rows.
    constexpr size_t budget = (size_t(1) << 30) / sizeof(double);
    const int tile = std::min(n, std::max(1, int(budget / n)));
    auto stream = ws.stream;
    auto blas = ws.blas;
    double* P = ws.p.reserve(nd);
    double* M = ws.m.reserve(dd);
    double* Q = ws.q.reserve(nd);
    double* S = ws.scores.reserve(size_t(tile) * n);
    double* U = ws.u.reserve(nd);
    double* E = ws.energy.reserve(n);
    double* cur = ws.field.reserve(cells);
    double* next = ws.next.reserve(cells);
    auto* ij = ws.coords.reserve(size_t(2) * n);
    constexpr int max_blocks = 256;
    const int blocks = int(std::min<size_t>(max_blocks, (cells + 255) / 256));
    double* bounds = ws.bounds.reserve(blocks);
    double negatives[max_blocks];

    check(cudaMemcpyAsync(P, p, nd * sizeof(double), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(M, m, dd * sizeof(double), cudaMemcpyHostToDevice, stream));
    const double one = 1.0, zero = 0.0, scale = 1.0 / std::sqrt(double(d));

    // cuBLAS sees the transpose of each row-major matrix:
    // Q^T = M^T P^T, S^T = P Q^T/sqrt(d), U^T = P^T softmax(S)^T.
    check(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, d, n, d, &one, M, d, P, d, &zero, Q, d));
    auto attention = [&](double margin) {
        for (int off = 0; off < n; off += tile) {
            const int r = std::min(tile, n - off);
            check(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, r, d, &scale, P, d, Q + size_t(off) * d, d,
                              &zero, S, n));
            if (margin > 0) {
                refine<<<r, 256, 0, stream>>>(S, P, M, off, n, d, std::sqrt(double(d)), margin);
                check(cudaGetLastError());
            }
            normalize_rows(S, r, n, stream);
            check(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, d, r, n, &one, P, d, S, n, &zero,
                              U + size_t(off) * d, d));
        }
        energy_norm<<<(n + 7) / 8, 256, 0, stream>>>(U, E, n, d);
        check(cudaGetLastError());
    };
    const bool ordered = accuracy.start_ordered();
    attention(ordered ? accuracy.margin() : 0);

    // The initial field transfer can overlap the queued attention work.
    check(cudaMemcpyAsync(cur, grid, cells * sizeof(double), cudaMemcpyHostToDevice, ws.copy));
    check(cudaMemcpyAsync(ij, coords, size_t(2) * n * sizeof(int64_t), cudaMemcpyHostToDevice, ws.copy));
    if (!ordered) {
        negative_bound<<<blocks, 256, 0, ws.copy>>>(cur, cells, bounds);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(negatives, bounds, blocks * sizeof(double), cudaMemcpyDeviceToHost, ws.copy));
    }
    auto read_energy = [&] {
        check(cudaMemcpyAsync(energy, E, size_t(n) * sizeof(double), cudaMemcpyDeviceToHost, stream));
    };
    read_energy();
    check(cudaStreamSynchronize(ws.copy));
    if (!ordered) {
        check(cudaStreamSynchronize(stream));
        double negative = *std::max_element(negatives, negatives + blocks);
        if (accuracy.needs_refinement(energy, coords, n, w, steps, dt, negative)) {
            attention(accuracy.margin());
            read_energy();
        }
    }
    deposit<<<(n + 255) / 256, 256, 0, stream>>>(cur, ij, E, n, w);
    check(cudaGetLastError());
    if (dt != 0.0) {
        while (steps >= 2) {
            launch_stencil<2>(cur, next, h, w, dt, stream);
            std::swap(cur, next);
            steps -= 2;
        }
        if (steps) {
            launch_stencil<1>(cur, next, h, w, dt, stream);
            std::swap(cur, next);
        }
        check(cudaGetLastError());
    }
    check(cudaMemcpyAsync(out, cur, cells * sizeof(double), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
}
} // namespace

const char* run_gpu(const double* p, const double* m, const double* grid, const int64_t* coords, int n,
                    int d, int h, int w, int steps, double dt, double* out, double* energy) {
    try {
        static thread_local Workspace ws;
        if (pipeline(ws, p, m, grid, coords, n, d, h, w, steps, dt, out, energy)) return nullptr;
        const Accuracy accuracy(p, m, n, d);
        compute(ws, p, m, grid, coords, n, d, h, w, steps, dt, out, energy, accuracy);
        return nullptr;
    } catch (const char* error) {
        cudaDeviceSynchronize(); // Finish any outstanding transfers before returning.
        return error;
    }
}
