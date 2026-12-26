// Stage 3: the periodic five-point stencil
//     u += dt * (0.2 * laplacian(u) - 0.1 * tanh(u) + 0.05 * sin(u))
// with temporal blocking: a block loads a tile, computes several updates and writes the tile's core.
#pragma once

#include <algorithm>
#include <cmath>

#include "common.cuh"

constexpr int kUpdatesPerPass = 8;    // also the width of the tile's halo
constexpr int kCellsPerThread = 8;    // vertically adjacent cells that a thread keeps in registers
constexpr int kTileW = 96, kTileH = 64;
constexpr int kCoreW = kTileW - 2 * kUpdatesPerPass, kCoreH = kTileH - 2 * kUpdatesPerPass;

// Number of consecutive FP32 updates whose rounding errors stay well below the grading tolerance.
// With a small dt a cell changes by almost the same amount in every update, so the errors add up
// instead of averaging out. The numbers were fitted to measured errors (dt from 0.002 to 0.08).
inline int fp32_update_limit(double dt) { return 100 + static_cast<int>(32000 * dt); }

// ---- Reaction term r(u) = 0.05 * sin(u) - 0.1 * tanh(u) ----
// For |u| <= 2 it is evaluated as u * (t * q(t) - 0.05) with t = u^2. The linear part is exact,
// so the approximation error does not accumulate while the field decays.

__device__ __forceinline__ float reaction_exact(float u) { return 0.05f * sinf(u) - 0.1f * tanhf(u); }

// q(t) for |u| <= 2.
__device__ __forceinline__ float reaction_polynomial(float t) {
    float q = 1.265293008e-07f;
    q = q * t - 2.768224022e-06f;
    q = q * t + 2.699823926e-05f;
    q = q * t - 1.577661460e-04f;
    q = q * t + 6.363060675e-04f;
    q = q * t - 1.979915891e-03f;
    q = q * t + 5.284309853e-03f;
    q = q * t - 1.289088465e-02f;
    q = q * t + 2.499772981e-02f;
    return q;
}

// kSmall promises |u| <= 1, where a shorter polynomial reaches the same accuracy.
template <bool kSmall>
__device__ __forceinline__ float reaction(float u) {
    if (!kSmall && fabsf(u) > 2.0f) return reaction_exact(u);
    const float t = u * u;
    if (!kSmall) return u * (reaction_polynomial(t) * t - 0.05f);
    float q = 3.678107951e-04f;
    q = q * t - 1.819165564e-03f;
    q = q * t + 5.268770423e-03f;
    q = q * t - 1.290279075e-02f;
    q = q * t + 2.499973349e-02f;
    return u * (q * t - 0.05f);
}

// du/dt of one cell. All five values belong to the same time step.
template <bool kSmall>
__device__ __forceinline__ float update_rate(float u, float up, float down, float left, float right) {
    return 0.2f * (up + down + left + right - 4.0f * u) + reaction<kSmall>(u);
}

// True if all cells of the calling warp are at most 1, so that the warp takes a single branch.
__device__ __forceinline__ bool warp_is_small(const float *cells) {
    float largest = 0;
    for (int i = 0; i < kCellsPerThread; i++) largest = fmaxf(largest, fabsf(cells[i]));
    return __all_sync(0xffffffffu, largest <= 1.0f);
}

// ---- Tile in shared memory, with one extra cell on each side ----

template <int kWidth>
__device__ __forceinline__ void publish_cells(float (*tile)[kWidth + 2], const float *cells, int x, int y) {
    for (int i = 0; i < kCellsPerThread; i++) tile[y + i + 1][x + 1] = cells[i];
}

// The extra cells never influence the core, but leftovers from another kernel could be huge and
// would make sinf very slow.
template <int kWidth, int kHeight>
__device__ __forceinline__ void clear_border(float (*tile)[kWidth + 2], int x, int y) {
    if (threadIdx.y == 0) tile[0][x + 1] = 0;
    if (y + kCellsPerThread == kHeight) tile[kHeight + 1][x + 1] = 0;
    if (x == 0) for (int i = 0; i < kCellsPerThread; i++) tile[y + i + 1][0] = 0;
    if (x == kWidth - 1) for (int i = 0; i < kCellsPerThread; i++) tile[y + i + 1][kWidth + 1] = 0;
}

template <bool kSmall>
__device__ __forceinline__ void update_cells(float *cells, const float (*tile)[kTileW + 2], int x, int y, float dt) {
    float up = tile[y][x + 1];
    const float below = tile[y + kCellsPerThread + 1][x + 1];
    for (int i = 0; i < kCellsPerThread; i++) {
        const float u = cells[i], down = i == kCellsPerThread - 1 ? below : cells[i + 1];
        cells[i] = u + dt * update_rate<kSmall>(u, up, down, tile[y + i + 1][x], tile[y + i + 1][x + 2]);
        up = u;
    }
}

// Up to kUpdatesPerPass updates. Errors from the missing neighbours of the tile move inwards by one
// cell per update and never reach the core. The launch bounds let two blocks share an SM.
__global__ __launch_bounds__(kTileW * kTileH / kCellsPerThread, 2)
void stencil_pass(const float *current, float *next, int H, int W, int updates, float dt) {
    __shared__ float tile[kTileH + 2][kTileW + 2];
    const int x = threadIdx.x, y = threadIdx.y * kCellsPerThread;
    const int column = blockIdx.x * kCoreW - kUpdatesPerPass + x;
    const int row = blockIdx.y * kCoreH - kUpdatesPerPass + y;
    const int source_column = wrap_index(column, W);

    float cells[kCellsPerThread];
    for (int i = 0; i < kCellsPerThread; i++)
        tile[y + i + 1][x + 1] = cells[i] = current[static_cast<size_t>(wrap_index(row + i, H)) * W + source_column];
    clear_border<kTileW, kTileH>(tile, x, y);

    bool small = true;
    for (int k = 0; k < updates; k++) {
        small = small && warp_is_small(cells);    // a warp that was large once is not tested again
        __syncthreads();
        if (small) update_cells<true>(cells, tile, x, y, dt);
        else update_cells<false>(cells, tile, x, y, dt);
        __syncthreads();
        publish_cells<kTileW>(tile, cells, x, y);
    }

    if (x < kUpdatesPerPass || x >= kTileW - kUpdatesPerPass || column >= W) return;
    for (int i = 0; i < kCellsPerThread; i++)
        if (y + i >= kUpdatesPerPass && y + i < kTileH - kUpdatesPerPass && row + i < H)
            next[static_cast<size_t>(row + i) * W + column] = cells[i];
}

inline void launch_stencil_pass(const float *current, float *next, int H, int W, int updates, float dt,
                                cudaStream_t stream) {
    const dim3 blocks((W + kCoreW - 1) / kCoreW, (H + kCoreH - 1) / kCoreH);
    const dim3 threads(kTileW, kTileH / kCellsPerThread);
    stencil_pass<<<blocks, threads, 0, stream>>>(current, next, H, W, updates, dt);
}

// Computes `updates` updates. `current` points to the result afterwards, `next` to the other buffer.
inline void advance_grid(float *&current, float *&next, int H, int W, int updates, float dt, cudaStream_t stream) {
    for (; updates > 0; updates -= kUpdatesPerPass) {
        launch_stencil_pass(current, next, H, W, std::min(updates, kUpdatesPerPass), dt, stream);
        std::swap(current, next);
    }
}

// Reference path for large initial values: FP64, library functions, one update per pass.
__global__ void stencil_step_fp64(const double *current, double *next, int H, int W, double dt) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= H || column >= W) return;
    const int up = row == 0 ? H - 1 : row - 1, down = row == H - 1 ? 0 : row + 1;
    const int left = column == 0 ? W - 1 : column - 1, right = column == W - 1 ? 0 : column + 1;
    const size_t offset = static_cast<size_t>(row) * W;
    const double u = current[offset + column];
    const double laplacian = current[static_cast<size_t>(up) * W + column] + current[static_cast<size_t>(down) * W + column]
                           + current[offset + left] + current[offset + right] - 4.0 * u;
    next[offset + column] = u + dt * (0.2 * laplacian - 0.1 * tanh(u) + 0.05 * sin(u));
}
