#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,      \
                         __LINE__, cudaGetErrorString(err__));               \
            return 1;                                                        \
        }                                                                    \
    } while (0)

#define CUBLAS_CHECK(call)                                                   \
    do {                                                                     \
        cublasStatus_t st__ = (call);                                        \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                 \
            std::fprintf(stderr, "cuBLAS error at %s:%d: status=%d\n",       \
                         __FILE__, __LINE__, static_cast<int>(st__));        \
            return 2;                                                        \
        }                                                                    \
    } while (0)

// Reusable device scratch workspace (stateless w.r.t. outputs; avoids per-call
// cudaMalloc/cudaFree and cublasCreate overhead).
struct Workspace {
    cublasHandle_t cublas = nullptr;

    double* d_P = nullptr;
    size_t cap_P = 0;

    double* d_M = nullptr;
    size_t cap_M = 0;

    double* d_Q = nullptr;
    size_t cap_Q = 0;

    double* d_S = nullptr;
    size_t cap_S = 0;

    double* d_U = nullptr;
    size_t cap_U = 0;

    double* d_energy = nullptr;
    size_t cap_energy = 0;

    int64_t* d_coords = nullptr;
    size_t cap_coords = 0;

    double* d_grid_a = nullptr;
    size_t cap_grid_a = 0;

    double* d_grid_b = nullptr;
    size_t cap_grid_b = 0;
};

Workspace g_ws;

template <typename T>
int ensure_buf(T** ptr, size_t* cap_elems, size_t need_elems) {
    if (need_elems <= *cap_elems) {
        return 0;
    }
    if (*ptr != nullptr) {
        CUDA_CHECK(cudaFree(*ptr));
        *ptr = nullptr;
        *cap_elems = 0;
    }
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(ptr), need_elems * sizeof(T)));
    *cap_elems = need_elems;
    return 0;
}

__device__ __forceinline__ double warp_reduce_max(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmax(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Phase 1c: Numerically stable row-wise softmax in-place on S (N x N).
// One block of 256 threads (8 warps) processes one row i.
__global__ void softmax_rows_kernel(double* __restrict__ S, int N) {
    constexpr int NUM_WARPS = 8;
    __shared__ double smem[NUM_WARPS];
    __shared__ double s_row_max;
    __shared__ double s_row_sum;

    const int row_idx = blockIdx.x;
    if (row_idx >= N) return;

    double* row = S + static_cast<size_t>(row_idx) * static_cast<size_t>(N);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    // Pass 1: row maximum
    double local_max = -INFINITY;
    for (int j = tid; j < N; j += blockDim.x) {
        local_max = fmax(local_max, row[j]);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[warp_id] = local_max;
    __syncthreads();

    if (warp_id == 0) {
        double v = (lane < NUM_WARPS) ? smem[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) s_row_max = v;
    }
    __syncthreads();
    const double row_max = s_row_max;

    // Pass 2: exp(x - row_max) and row sum
    double local_sum = 0.0;
    for (int j = tid; j < N; j += blockDim.x) {
        double ev = exp(row[j] - row_max);
        row[j] = ev;
        local_sum += ev;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[warp_id] = local_sum;
    __syncthreads();

    if (warp_id == 0) {
        double v = (lane < NUM_WARPS) ? smem[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) s_row_sum = v;
    }
    __syncthreads();
    const double inv_sum = 1.0 / s_row_sum;

    // Pass 3: normalize row
    for (int j = tid; j < N; j += blockDim.x) {
        row[j] *= inv_sum;
    }
}

// Phase 1e + Phase 2 fused:
// Compute energy[i] = sum_d U[i, d]^2 and scatter-add into grid[r_i, c_i].
// One warp (32 threads) per particle gives coalesced loads over D.
__global__ void energy_and_scatter_kernel(const double* __restrict__ U,
                                          const int64_t* __restrict__ coords,
                                          double* __restrict__ energy,
                                          double* __restrict__ grid,
                                          int N,
                                          int D,
                                          int W) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int i = blockIdx.x * warps_per_block + warp_in_block;
    if (i >= N) return;

    const double* u_row = U + static_cast<size_t>(i) * static_cast<size_t>(D);
    double sum_sq = 0.0;
    for (int d = lane; d < D; d += 32) {
        double val = u_row[d];
        sum_sq += val * val;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    if (lane == 0) {
        energy[i] = sum_sq;
        const int64_t r = coords[static_cast<size_t>(i) * 2];
        const int64_t c = coords[static_cast<size_t>(i) * 2 + 1];
        atomicAdd(&grid[static_cast<size_t>(r) * static_cast<size_t>(W) + static_cast<size_t>(c)],
                  sum_sq);
    }
}

// Phase 3: One synchronous step of the 2D periodic 5-point nonlinear stencil.
__global__ void stencil_step_kernel(const double* __restrict__ prev,
                                    double* __restrict__ next,
                                    int H,
                                    int W,
                                    double dt) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= H || c >= W) return;

    const int r_up = (r == 0) ? (H - 1) : (r - 1);
    const int r_down = (r == H - 1) ? 0 : (r + 1);
    const int c_left = (c == 0) ? (W - 1) : (c - 1);
    const int c_right = (c == W - 1) ? 0 : (c + 1);

    const size_t stride = static_cast<size_t>(W);
    const double center = prev[static_cast<size_t>(r) * stride + static_cast<size_t>(c)];
    const double up = prev[static_cast<size_t>(r_up) * stride + static_cast<size_t>(c)];
    const double down = prev[static_cast<size_t>(r_down) * stride + static_cast<size_t>(c)];
    const double left = prev[static_cast<size_t>(r) * stride + static_cast<size_t>(c_left)];
    const double right = prev[static_cast<size_t>(r) * stride + static_cast<size_t>(c_right)];

    const double lap = up + down + left + right - 4.0 * center;
    const double rhs = 0.2 * lap - 0.1 * tanh(center) + 0.05 * sin(center);
    next[static_cast<size_t>(r) * stride + static_cast<size_t>(c)] = center + dt * rhs;
}

}  // namespace

extern "C" int solve_cuda(const double* h_P,
                          const double* h_M,
                          const double* h_grid,
                          const int64_t* h_coords,
                          int N,
                          int D,
                          int H,
                          int W,
                          int steps,
                          double dt,
                          double* h_out_grid,
                          double* h_out_energy) {
    if (g_ws.cublas == nullptr) {
        CUBLAS_CHECK(cublasCreate(&g_ws.cublas));
    }

    const size_t n_sz = static_cast<size_t>(N);
    const size_t d_sz = static_cast<size_t>(D);
    const size_t grid_sz = static_cast<size_t>(H) * static_cast<size_t>(W);

    if (ensure_buf(&g_ws.d_P, &g_ws.cap_P, n_sz * d_sz)) return 1;
    if (ensure_buf(&g_ws.d_M, &g_ws.cap_M, d_sz * d_sz)) return 1;
    if (ensure_buf(&g_ws.d_Q, &g_ws.cap_Q, n_sz * d_sz)) return 1;
    if (ensure_buf(&g_ws.d_S, &g_ws.cap_S, n_sz * n_sz)) return 1;
    if (ensure_buf(&g_ws.d_U, &g_ws.cap_U, n_sz * d_sz)) return 1;
    if (ensure_buf(&g_ws.d_energy, &g_ws.cap_energy, n_sz)) return 1;
    if (ensure_buf(&g_ws.d_coords, &g_ws.cap_coords, n_sz * 2)) return 1;
    if (ensure_buf(&g_ws.d_grid_a, &g_ws.cap_grid_a, grid_sz)) return 1;
    if (steps > 0) {
        if (ensure_buf(&g_ws.d_grid_b, &g_ws.cap_grid_b, grid_sz)) return 1;
    }

    // Copy inputs H2D
    CUDA_CHECK(cudaMemcpy(g_ws.d_P, h_P, n_sz * d_sz * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ws.d_M, h_M, d_sz * d_sz * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ws.d_coords, h_coords, n_sz * 2 * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_ws.d_grid_a, h_grid, grid_sz * sizeof(double), cudaMemcpyHostToDevice));

    // Phase 1a: Q(N, D) = (1 / sqrt(D)) * P(N, D) @ M(D, D)
    // In column-major: Q^T(D, N) = alpha * M^T(D, D) @ P^T(D, N)
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D));
    const double one = 1.0;
    const double zero = 0.0;
    CUBLAS_CHECK(cublasDgemm(g_ws.cublas,
                             CUBLAS_OP_N,
                             CUBLAS_OP_N,
                             D,
                             N,
                             D,
                             &inv_sqrt_d,
                             g_ws.d_M,
                             D,
                             g_ws.d_P,
                             D,
                             &zero,
                             g_ws.d_Q,
                             D));

    // Phase 1b: S(N, N) = Q(N, D) @ P(N, D)^T
    // In column-major: S^T(N, N) = P(N, D) @ Q^T(D, N) = (P^T)^T @ Q^T
    CUBLAS_CHECK(cublasDgemm(g_ws.cublas,
                             CUBLAS_OP_T,
                             CUBLAS_OP_N,
                             N,
                             N,
                             D,
                             &one,
                             g_ws.d_P,
                             D,
                             g_ws.d_Q,
                             D,
                             &zero,
                             g_ws.d_S,
                             N));

    // Phase 1c: A = softmax(S) in-place per row
    softmax_rows_kernel<<<N, 256>>>(g_ws.d_S, N);
    CUDA_CHECK(cudaGetLastError());

    // Phase 1d: U(N, D) = A(N, N) @ P(N, D)
    // In column-major: U^T(D, N) = P^T(D, N) @ A^T(N, N)
    CUBLAS_CHECK(cublasDgemm(g_ws.cublas,
                             CUBLAS_OP_N,
                             CUBLAS_OP_N,
                             D,
                             N,
                             N,
                             &one,
                             g_ws.d_P,
                             D,
                             g_ws.d_S,
                             N,
                             &zero,
                             g_ws.d_U,
                             D));

    // Phase 1e + Phase 2: energy[i] = ||U[i]||_2^2 and atomic scatter-add into d_grid_a
    constexpr int SCATTER_THREADS = 256;  // 8 warps per block
    const int scatter_blocks = (N + (SCATTER_THREADS / 32) - 1) / (SCATTER_THREADS / 32);
    energy_and_scatter_kernel<<<scatter_blocks, SCATTER_THREADS>>>(
        g_ws.d_U, g_ws.d_coords, g_ws.d_energy, g_ws.d_grid_a, N, D, W);
    CUDA_CHECK(cudaGetLastError());

    // Phase 3: Periodic 2D 5-point reaction-diffusion (ping-pong double buffering)
    double* cur = g_ws.d_grid_a;
    double* nxt = g_ws.d_grid_b;
    if (steps > 0) {
        const dim3 block(16, 16);
        const dim3 grid((W + block.x - 1) / block.x, (H + block.y - 1) / block.y);
        for (int s = 0; s < steps; ++s) {
            stencil_step_kernel<<<grid, block>>>(cur, nxt, H, W, dt);
            CUDA_CHECK(cudaGetLastError());
            double* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
    }

    // Copy results D2H (synchronous on default stream -> ensures GPU work is done)
    CUDA_CHECK(cudaMemcpy(h_out_grid, cur, grid_sz * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_energy, g_ws.d_energy, n_sz * sizeof(double), cudaMemcpyDeviceToHost));
    return 0;
}
