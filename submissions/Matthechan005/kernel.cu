// Custom CUDA kernels for Operation LegacyFlow attempt 2.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_70,code=sm_70 --shared -Xcompiler -fPIC kernel.cu -o liblegacyflow_kernels.so

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ int wrap_mod(int v, int n) {
    int r = v % n;
    return (r < 0) ? (r + n) : r;
}

__device__ __forceinline__ int wrap_tile(int v, int n, bool n_ge_tile) {
    // Tile extends at most one tile-width past the valid range on either side.
    if (n_ge_tile) {
        if (v < 0) v += n;
        else if (v >= n) v -= n;
        return v;
    }
    return wrap_mod(v, n);
}

// Range-reduce x (radians) in FP64 using a two-double 2*pi split, then evaluate
// sin in FP32. Accuracy is safe for large arguments because the reduction is done
// in double precision before the final cast.
__device__ __forceinline__ float sin_from_double(double x) {
    const double INV_2PI = 0.15915494309189533576888376337251436;
    const double TWO_PI_HI = 6.28318530717958623199592693708837032318115234375;
    const double TWO_PI_LO = 2.449293598294706414342600466197121719e-16;
    double n = rint(x * INV_2PI);
    double r = fma(-n, TWO_PI_HI, x);
    r = fma(-n, TWO_PI_LO, r);
    return sinf(static_cast<float>(r));
}

__global__ void scatter_add_kernel(double* __restrict__ grid,
                                   const double* __restrict__ energy,
                                   const long long* __restrict__ coords,
                                   long long N, long long W) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < N; i += stride) {
        long long r = coords[2 * i];
        long long c = coords[2 * i + 1];
        atomicAdd(&grid[r * W + c], energy[i]);
    }
}

__device__ __forceinline__ double warp_reduce_max(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmax(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// In-place row softmax: FP64 max/subtract/sum/divide, FP32 exp.
__global__ void softmax_rows_kernel(double* __restrict__ S, int N) {
    constexpr int WARPS = 8;  // blockDim.x == 256
    __shared__ double warp_vals[WARPS];
    const int row = blockIdx.x;
    double* rowptr = S + (long long)row * N;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    double local_max = -INFINITY;
    for (int j = tid; j < N; j += blockDim.x) {
        local_max = fmax(local_max, rowptr[j]);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) warp_vals[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < WARPS) ? warp_vals[lane] : -INFINITY;
        v = warp_reduce_max(v);
        if (lane == 0) warp_vals[0] = v;
    }
    __syncthreads();
    const double rowmax = warp_vals[0];

    double local_sum = 0.0;
    for (int j = tid; j < N; j += blockDim.x) {
        double e = static_cast<double>(expf(static_cast<float>(rowptr[j] - rowmax)));
        rowptr[j] = e;
        local_sum += e;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) warp_vals[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < WARPS) ? warp_vals[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) warp_vals[0] = v;
    }
    __syncthreads();
    const double rowsum = warp_vals[0];

    for (int j = tid; j < N; j += blockDim.x) {
        rowptr[j] = rowptr[j] / rowsum;
    }
}

// One warp per row: energy[row] = sum_d U[row,d]^2 in FP64.
__global__ void energy_rows_kernel(const double* __restrict__ U,
                                   double* __restrict__ energy,
                                   int N, int D) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    const double* uptr = U + (long long)row * D;
    double sum = 0.0;
    for (int d = lane; d < D; d += 32) {
        double v = uptr[d];
        sum += v * v;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) energy[row] = sum;
}

constexpr int TX = 32;
constexpr int TY = 16;

// Temporal-blocked periodic stencil: a block loads a tile with halo radius R,
// advances R steps in shared memory, then writes only the TX x TY interior.
__global__ void stencil_chunk_kernel(const double* __restrict__ cur,
                                     double* __restrict__ nxt,
                                     int H, int W, int R, double dt) {
    extern __shared__ double smem[];
    const int cols = TX + 2 * R;
    const int rows = TY + 2 * R;
    double* buf0 = smem;
    double* buf1 = smem + rows * cols;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TX + tx;
    const int nthreads = TX * TY;
    const int block_x = blockIdx.x * TX;
    const int block_y = blockIdx.y * TY;
    const bool wide_x = (W >= TX + 2 * R);
    const bool wide_y = (H >= TY + 2 * R);

    const int tile_elems = rows * cols;
    for (int k = tid; k < tile_elems; k += nthreads) {
        int lx = k % cols;
        int ly = k / cols;
        int gx = block_x + lx - R;
        int gy = block_y + ly - R;
        int wx = wrap_tile(gx, W, wide_x);
        int wy = wrap_tile(gy, H, wide_y);
        buf0[k] = cur[(long long)wy * W + wx];
    }
    __syncthreads();

    double* prev = buf0;
    double* next = buf1;
    for (int t = 1; t <= R; ++t) {
        int arows = rows - 2 * t;
        int acols = cols - 2 * t;
        int cells = arows * acols;
        for (int idx = tid; idx < cells; idx += nthreads) {
            int ly = idx / acols;
            int lx = idx % acols;
            int iy = t + ly;
            int ix = t + lx;
            int k = iy * cols + ix;
            double center = prev[k];
            double up = prev[k - cols];
            double down = prev[k + cols];
            double left = prev[k - 1];
            double right = prev[k + 1];
            double lap = up + down + left + right - 4.0 * center;
            double th = static_cast<double>(tanhf(static_cast<float>(center)));
            double sn = static_cast<double>(sin_from_double(center));
            double rhs = 0.2 * lap - 0.1 * th + 0.05 * sn;
            next[k] = center + dt * rhs;
        }
        __syncthreads();
        double* tmp = prev;
        prev = next;
        next = tmp;
    }

    for (int idx = tid; idx < TY * TX; idx += nthreads) {
        int ly = idx / TX;
        int lx = idx % TX;
        int gx = block_x + lx;
        int gy = block_y + ly;
        if (gx < W && gy < H) {
            int k = (R + ly) * cols + (R + lx);
            nxt[(long long)gy * W + gx] = prev[k];
        }
    }
}

}  // namespace

extern "C" {

void lf_launch_scatter(double* grid, const double* energy,
                       const long long* coords, long long N, long long W,
                       void* stream_ptr) {
    if (N <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    const int block = 256;
    long long blocks_ll = (N + block - 1) / block;
    int blocks = (blocks_ll > 4096) ? 4096 : static_cast<int>(blocks_ll);
    scatter_add_kernel<<<blocks, block, 0, stream>>>(grid, energy, coords, N, W);
}

void lf_launch_softmax(double* S, int N, void* stream_ptr) {
    if (N <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    softmax_rows_kernel<<<N, 256, 0, stream>>>(S, N);
}

void lf_launch_energy(const double* U, double* energy, int N, int D,
                      void* stream_ptr) {
    if (N <= 0) return;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    const int warps_per_block = 8;  // 256 threads
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    energy_rows_kernel<<<blocks, 256, 0, stream>>>(U, energy, N, D);
}

int lf_launch_stencil_loop(double* buf_a, double* buf_b,
                           int H, int W, int steps, double dt,
                           void* stream_ptr) {
    if (steps <= 0) return 0;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
    const int MAX_CHUNK = 4;
    dim3 block(TX, TY);
    dim3 grid((W + TX - 1) / TX, (H + TY - 1) / TY);
    double* cur = buf_a;
    double* nxt = buf_b;
    int remaining = steps;
    int parity = 0;
    while (remaining > 0) {
        int R = (remaining > MAX_CHUNK) ? MAX_CHUNK : remaining;
        int rows = TY + 2 * R;
        int cols = TX + 2 * R;
        size_t smem_bytes = static_cast<size_t>(2) * rows * cols * sizeof(double);
        stencil_chunk_kernel<<<grid, block, smem_bytes, stream>>>(cur, nxt, H, W, R, dt);
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
        parity ^= 1;
        remaining -= R;
    }
    return parity;
}

int lf_poll_error() {
    return static_cast<int>(cudaGetLastError());
}

const char* lf_error_string(int err) {
    return cudaGetErrorString(static_cast<cudaError_t>(err));
}

}  // extern "C"
