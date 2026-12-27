#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__global__ void scatter_add_kernel(double* __restrict__ grid, const int64_t* __restrict__ coords, const double* __restrict__ energy, int64_t N, int64_t H, int64_t W) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (idx < N) {
        atomicAdd(&grid[coords[2 * idx] * W + coords[2 * idx + 1]], energy[idx]);
    }
}

__global__ void stencil_step_kernel(const double* __restrict__ cur, double* __restrict__ nxt, int H, int W, double dt) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= H || c >= W) return;

    int r_up = (r == 0) ? (H - 1) : (r - 1);
    int r_down = (r == H - 1) ? 0 : (r + 1);
    int c_left = (c == 0) ? (W - 1) : (c - 1);
    int c_right = (c == W - 1) ? 0 : (c + 1);

    int row_off = r * W;
    double center = cur[row_off + c];
    double lap = cur[r_up * W + c] + cur[r_down * W + c] + cur[row_off + c_left] + cur[row_off + c_right] - 4.0 * center;
    nxt[row_off + c] = center + dt * (0.2 * lap - 0.1 * tanh(center) + 0.05 * sin(center));
}
static double *d_buf_a = nullptr, *d_buf_b = nullptr, *d_energy = nullptr;
static int64_t *d_coords = nullptr;
static size_t cap_grid = 0, cap_part = 0;

extern "C" int run_grid_pde(const double* h_grid, const int64_t* h_coords, const double* h_energy, double* h_out, int64_t N, int64_t H, int64_t W, int64_t steps, double dt) {
    size_t g_bytes = (size_t)H * (size_t)W * sizeof(double);
    if (g_bytes > cap_grid) {
        if (d_buf_a) cudaFree(d_buf_a);
        if (d_buf_b) cudaFree(d_buf_b);
        if (cudaMalloc(&d_buf_a, g_bytes) != cudaSuccess || cudaMalloc(&d_buf_b, g_bytes) != cudaSuccess) return 1;
        cap_grid = g_bytes;
    }
    if (cudaMemcpy(d_buf_a, h_grid, g_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return 2;

    if (N > 0) {
        if ((size_t)N > cap_part) {
            if (d_coords) cudaFree(d_coords);
            if (d_energy) cudaFree(d_energy);
            if (cudaMalloc(&d_coords, (size_t)N * 2 * sizeof(int64_t)) != cudaSuccess || cudaMalloc(&d_energy, (size_t)N * sizeof(double)) != cudaSuccess) return 3;
            cap_part = (size_t)N;
        }
        cudaMemcpy(d_coords, h_coords, (size_t)N * 2 * sizeof(int64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_energy, h_energy, (size_t)N * sizeof(double), cudaMemcpyHostToDevice);
        scatter_add_kernel<<<(int)((N + 255) / 256), 256>>>(d_buf_a, d_coords, d_energy, N, H, W);
    }

    double *cur = d_buf_a, *nxt = d_buf_b;
    if (steps > 0 && H > 0 && W > 0) {
        dim3 block(32, 8), grid_dim((W + 31) / 32, (H + 7) / 8);
        for (int64_t s = 0; s < steps; ++s) {
            stencil_step_kernel<<<grid_dim, block>>>(cur, nxt, (int)H, (int)W, dt);
            double* tmp = cur; cur = nxt; nxt = tmp;
        }
    }
    if (cudaMemcpy(h_out, cur, g_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
    return 0;
}
