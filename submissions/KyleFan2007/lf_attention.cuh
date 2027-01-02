#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <math_constants.h>

// FP64 row-major attention. Only a slab of the score matrix is resident.
// One allocation, owned by the caller. No device synchronization.
namespace lf_attn {

inline int rows_per_pass(int n, int d) {
    // Keep up to 256 MiB for Q and the in-place score slab. Align large
    // slabs to a tile multiple, allowing a smaller, arbitrary last pass.
    const size_t available = (size_t(256) << 20) / sizeof(double);
    const size_t rows = available / (size_t(n) + d);
    if (rows >= size_t(n)) return n;
    return rows >= 128 ? int(rows / 128 * 128) : (rows ? int(rows) : 1);
}

// Large magnitudes make regrouping the FP64 score sum risky, especially for
// almost tied logits. Detect that case on device without a host round-trip.
// This is a conservative practical trigger, not an error bound.
static __global__ void flag_scale(const double *p, size_t np,
                                  const double *m, size_t nm, int *flag) {
    int bad = 0;
    const size_t start = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(blockDim.x) * gridDim.x;
    for (size_t i = start; i < np; i += stride) bad |= fabs(p[i]) > 6.0;
    for (size_t i = start; i < nm; i += stride) bad |= fabs(m[i]) > 4.0;
    if (__syncthreads_or(bad) && threadIdx.x == 0) atomicExch(flag, 1);
}

static __global__ void repair_scores(const double *p, const double *m,
        const int *flag, int n, int d, int first, int count,
        double divisor, double *scores) {
    if (*flag == 0) return;
    // Reproduce the order of scalar products and additions. Avoid contraction.
    for (int r = blockIdx.x; r < count; r += gridDim.x) {
        const double *pi = p + size_t(first + r) * d;
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            const double *pj = p + size_t(j) * d;
            double sum = 0;
            for (int a = 0; a < d; ++a) {
                const double *ma = m + size_t(a) * d;
                for (int b = 0; b < d; ++b) {
                    const double term = __dmul_rn(__dmul_rn(pi[a], ma[b]), pj[b]);
                    sum = __dadd_rn(sum, term);
                }
            }
            scores[size_t(r) * n + j] = __ddiv_rn(sum, divisor);
        }
    }
}

template<bool Max>
__device__ __forceinline__ double combine(double a, double b) {
    return Max ? fmax(a,b) : a+b;
}

template<bool Max>
__device__ __forceinline__ double warp_reduce(double x) {
    #pragma unroll
    for (int delta=16; delta; delta>>=1)
        x = combine<Max>(x, __shfl_down_sync(0xffffffffu, x, delta));
    return x;
}

template<int Threads, bool Max>
__device__ __forceinline__ double block_reduce(double x, double *partial) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    x = warp_reduce<Max>(x);
    if (lane == 0) partial[warp] = x;
    __syncthreads();
    // All warps reduce the same short array to broadcast with one barrier.
    x = (lane < Threads/32) ? partial[lane] : (Max ? -CUDART_INF : 0.0);
    #pragma unroll
    for (int delta=Threads/64; delta; delta>>=1)
        x = combine<Max>(x, __shfl_down_sync(0xffffffffu, x, delta));
    return __shfl_sync(0xffffffffu, x, 0);
}

template<int Threads, int Items>
static __global__ __launch_bounds__(Threads) void softmax(double *s, int n) {
    // Distinct reduction buffers avoid a read/write hazard between the two
    // collectives when the first warp advances before the rest of the block.
    __shared__ double peaks[Threads/32], sums[Threads/32];
    double *row = s + size_t(blockIdx.x) * n;
    const int lane = threadIdx.x;
    double x[Items], peak = -CUDART_INF;
    #pragma unroll
    for (int j=0; j<Items; ++j) {
        const int i = j*Threads + lane;
        x[j] = i < n ? row[i] : -CUDART_INF;
        peak = fmax(peak, x[j]);
    }
    peak = block_reduce<Threads,true>(peak, peaks);
    double sum = 0.0;
    #pragma unroll
    for (int j=0; j<Items; ++j) {
        x[j] = exp(x[j]-peak);
        sum += x[j];
    }
    const double inv = 1.0/block_reduce<Threads,false>(sum, sums);
    #pragma unroll
    for (int j=0; j<Items; ++j) {
        const int i = j*Threads + lane;
        if (i<n) row[i] = x[j]*inv;
    }
}

static __global__ void wide_softmax(double *s, int n) {
    __shared__ double peaks[8], sums[8];
    double *row = s + size_t(blockIdx.x) * n;
    double peak = -CUDART_INF;
    for (int j=threadIdx.x; j<n; j+=256) peak = fmax(peak,row[j]);
    peak = block_reduce<256,true>(peak,peaks);
    double sum = 0.0;
    for (int j=threadIdx.x; j<n; j+=256) {
        const double e = exp(row[j]-peak);
        row[j] = e;
        sum += e;
    }
    const double inv = 1.0/block_reduce<256,false>(sum,sums);
    for (int j=threadIdx.x; j<n; j+=256) row[j] *= inv;
}

inline void normalize(cudaStream_t stream, double *s, int n, int count) {
    if      (n <= 128)   softmax<64,2><<<count,64,0,stream>>>(s,n);
    else if (n <= 512)   softmax<128,4><<<count,128,0,stream>>>(s,n);
    else if (n <= 1024)  softmax<128,8><<<count,128,0,stream>>>(s,n);
    else if (n <= 2048)  softmax<256,8><<<count,256,0,stream>>>(s,n);
    else if (n <= 4096)  softmax<256,16><<<count,256,0,stream>>>(s,n);
    else if (n <= 8192)  softmax<256,32><<<count,256,0,stream>>>(s,n);
    else if (n <= 16384) softmax<512,32><<<count,512,0,stream>>>(s,n);
    else wide_softmax<<<count,256,0,stream>>>(s,n);
}

static __global__ void norm2(const double *u, int rows, int d, double *e) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;  // A whole warp takes the branch.
    const int lane = threadIdx.x & 31;
    u += size_t(r)*d;
    double sum = 0.0;
    for (int i=lane; i<d; i+=32) sum = fma(u[i],u[i],sum);
    sum = warp_reduce<false>(sum);
    if (lane == 0) e[r] = sum;
}
} // namespace lf_attn

inline size_t lf_attention_bytes(int n, int d) {
    if (n <= 0 || d <= 0) return 0;
    return sizeof(double) * (size_t(lf_attn::rows_per_pass(n,d))*(size_t(n)+d)+1);
}

inline int lf_attention(cublasHandle_t handle, cudaStream_t stream,
                        const double *p, const double *m, double *energy,
                        int n, int d, double *workspace, bool sensitive) {
    if (n <= 0 || d <= 0) return int(cudaErrorInvalidValue);
    const int rows = lf_attn::rows_per_pass(n,d);
    double *scores = workspace, *q = scores + size_t(rows)*n;
    int *flag = reinterpret_cast<int *>(q + size_t(rows)*d);
    const double one=1.0, zero=0.0, divisor=std::sqrt(double(d)), scale=1.0/divisor;

    cublasStatus_t status = cublasSetStream(handle,stream);
    if (status != CUBLAS_STATUS_SUCCESS) return 10000+int(status);
    cudaError_t err = cudaMemsetAsync(flag,sensitive ? 1 : 0,sizeof(int),stream);
    if (err != cudaSuccess) return int(err);
    const size_t blocks = (size_t(n+d)*d + 255)/256;
    if (!sensitive) lf_attn::flag_scale<<<unsigned(blocks>640?640:blocks),256,0,stream>>>(
        p,size_t(n)*d,m,size_t(d)*d,flag);
    for (int first=0; first<n; first+=rows) {
        const int b = n-first < rows ? n-first : rows;
        if (!sensitive) {
            // cuBLAS reads row-major arrays as their column-major transposes.
            // Q^T = M^T P_batch^T.
            status = cublasDgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,d,b,d,&one,
                                 m,d,p+size_t(first)*d,d,&zero,q,d);
            if (status != CUBLAS_STATUS_SUCCESS) return 10000+int(status);
            // S^T = P Q^T / sqrt(D).
            status = cublasDgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,b,d,&scale,
                                 p,d,q,d,&zero,scores,n);
            if (status != CUBLAS_STATUS_SUCCESS) return 10000+int(status);
        }
        lf_attn::repair_scores<<<(b<640?b:640),256,0,stream>>>(
            p,m,flag,n,d,first,b,divisor,scores);
        lf_attn::normalize(stream,scores,n,b);
        // Q is dead, so reuse it for U^T = P^T softmax(S)^T.
        status = cublasDgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,d,b,n,&one,
                             p,d,scores,n,&zero,q,d);
        if (status != CUBLAS_STATUS_SUCCESS) return 10000+int(status);
        lf_attn::norm2<<<(b+7)/8,256,0,stream>>>(q,b,d,energy+first);
    }
    return int(cudaGetLastError());
}
