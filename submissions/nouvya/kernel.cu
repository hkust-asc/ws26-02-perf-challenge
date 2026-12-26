#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdint.h>

static cublasHandle_t g_h = nullptr;
static double *d_P=0, *d_M=0, *d_Q=0, *d_S=0, *d_U=0, *d_E=0;
static double *d_g0=0, *d_g1=0;
static int64_t *d_C=0;
static size_t c_P=0, c_M=0, c_S=0, c_N=0, c_HW=0;

static void ensure(size_t n, size_t d, size_t hw) {
    if (!g_h) cublasCreate(&g_h);
    size_t nd = n * d, dd = d * d, nn = n * n;
    if (nd > c_P) {
        if (d_P) cudaFree(d_P);
        if (d_Q) cudaFree(d_Q);
        if (d_U) cudaFree(d_U);
        cudaMalloc(&d_P, nd * 8);
        cudaMalloc(&d_Q, nd * 8);
        cudaMalloc(&d_U, nd * 8);
        c_P = nd;
    }
    if (dd > c_M) {
        if (d_M) cudaFree(d_M);
        cudaMalloc(&d_M, dd * 8);
        c_M = dd;
    }
    if (nn > c_S) {
        if (d_S) cudaFree(d_S);
        cudaMalloc(&d_S, nn * 8);
        c_S = nn;
    }
    if (n > c_N) {
        if (d_E) cudaFree(d_E);
        if (d_C) cudaFree(d_C);
        cudaMalloc(&d_E, n * 8);
        cudaMalloc(&d_C, n * 2 * sizeof(int64_t));
        c_N = n;
    }
    if (hw > c_HW) {
        if (d_g0) cudaFree(d_g0);
        if (d_g1) cudaFree(d_g1);
        cudaMalloc(&d_g0, hw * 8);
        cudaMalloc(&d_g1, hw * 8);
        c_HW = hw;
    }
}

__device__ __forceinline__ double wmax(double v) {
    for (int m = 16; m > 0; m >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffff, v, m));
    return v;
}

__device__ __forceinline__ double wsum(double v) {
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);
    return v;
}

__global__ void softmax_d_k(double* __restrict__ S, int N) {
    __shared__ double sm[4];
    int row = blockIdx.x, tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    double* r = S + (size_t)row * N;

    double mx = -INFINITY;
    for (int j = tid; j < N; j += 128) mx = fmax(mx, r[j]);
    mx = wmax(mx);
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    mx = fmax(fmax(sm[0], sm[1]), fmax(sm[2], sm[3]));

    double sum = 0.0;
    for (int j = tid; j < N; j += 128) {
        double v = exp(r[j] - mx);
        r[j] = v;
        sum += v;
    }
    sum = wsum(sum);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    double inv = 1.0 / (sm[0] + sm[1] + sm[2] + sm[3]);
    for (int j = tid; j < N; j += 128) r[j] *= inv;
}

__global__ void energy_scatter_d_k(
    const double* __restrict__ U, const int64_t* __restrict__ C,
    double* __restrict__ E, double* __restrict__ G, int N, int D, int W
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double* u = U + (size_t)i * D;
    double e = 0.0;
    for (int d = 0; d < D; ++d) e += u[d] * u[d];
    E[i] = e;
    int64_t r = C[2 * i], c = C[2 * i + 1];
    atomicAdd(&G[r * W + c], e);
}

__global__ void stencil_d_k(
    const double* __restrict__ in, double* __restrict__ out,
    int H, int W, double dt
) {
    __shared__ double sh[10][34];
    int tx = threadIdx.x, ty = threadIdx.y;
    int c = blockIdx.x * 32 + tx;
    int r = blockIdx.y * 8 + ty;

    if (r < H && c < W) sh[ty + 1][tx + 1] = in[(size_t)r * W + c];
    if (ty == 0 && c < W) {
        int rr = (r == 0) ? H - 1 : r - 1;
        sh[0][tx + 1] = in[(size_t)rr * W + c];
    }
    if ((ty == 7 || r == H - 1) && r < H && c < W) {
        int rr = (r + 1 == H) ? 0 : r + 1;
        sh[ty + 2][tx + 1] = in[(size_t)rr * W + c];
    }
    if (tx == 0 && r < H) {
        int cc = (c == 0) ? W - 1 : c - 1;
        sh[ty + 1][0] = in[(size_t)r * W + cc];
    }
    if ((tx == 31 || c == W - 1) && r < H && c < W) {
        int cc = (c + 1 == W) ? 0 : c + 1;
        sh[ty + 1][tx + 2] = in[(size_t)r * W + cc];
    }
    __syncthreads();

    if (r >= H || c >= W) return;
    double v = sh[ty + 1][tx + 1];
    double lap = sh[ty][tx + 1] + sh[ty + 2][tx + 1]
               + sh[ty + 1][tx] + sh[ty + 1][tx + 2] - 4.0 * v;
    double rhs = 0.2 * lap - 0.1 * tanh(v) + 0.05 * sin(v);
    out[(size_t)r * W + c] = v + dt * rhs;
}

extern "C" void solve_cuda(
    const double* h_P, const double* h_M,
    const double* h_G, const int64_t* h_C,
    int N, int D, int H, int W, int steps, double dt,
    double* out_G, double* out_E
) {
    size_t hw = (size_t)H * W;
    ensure((size_t)N, (size_t)D, hw);
    cudaMemcpy(d_g0, h_G, hw * 8, cudaMemcpyHostToDevice);
    if (N > 0) {
        size_t nd = (size_t)N * D, dd = (size_t)D * D;
        cudaMemcpy(d_P, h_P, nd * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_M, h_M, dd * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_C, h_C, (size_t)N * 2 * sizeof(int64_t), cudaMemcpyHostToDevice);
        double one = 1.0, zero = 0.0, sc = 1.0 / sqrt((double)D);
        cublasDgemm(g_h, CUBLAS_OP_N, CUBLAS_OP_N, D, N, D, &one, d_M, D, d_P, D, &zero, d_Q, D);
        cublasDgemm(g_h, CUBLAS_OP_T, CUBLAS_OP_N, N, N, D, &sc, d_P, D, d_Q, D, &zero, d_S, N);
        softmax_d_k<<<N, 128>>>(d_S, N);
        cublasDgemm(g_h, CUBLAS_OP_N, CUBLAS_OP_N, D, N, N, &one, d_P, D, d_S, N, &zero, d_U, D);
        energy_scatter_d_k<<<(N + 127) / 128, 128>>>(d_U, d_C, d_E, d_g0, N, D, W);
    }
    dim3 blk(32, 8);
    dim3 grd((W + 31) / 32, (H + 7) / 8);
    double *cur = d_g0, *nxt = d_g1;
    for (int t = 0; t < steps; ++t) {
        stencil_d_k<<<grd, blk>>>(cur, nxt, H, W, dt);
        double* tmp = cur; cur = nxt; nxt = tmp;
    }
    cudaMemcpy(out_G, cur, hw * 8, cudaMemcpyDeviceToHost);
    if (N > 0) cudaMemcpy(out_E, d_E, (size_t)N * 8, cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
}
