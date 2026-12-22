#include <algorithm>
#include <cstdint>
#include <climits>
#include <cmath>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

extern "C" int lf_runtime_init() {
    const cudaError_t status = cudaSetDeviceFlags(cudaDeviceScheduleSpin);
    return status == cudaErrorSetOnActiveProcess ? cudaSuccess : status;
}

extern "C" void lf_stream_d2f(const double* input, float* output, long cells);
extern "C" void lf_stream_d2f_rows(const double* input, float* output, int rows, int width,
                                   int stride);
extern "C" void lf_stream_f2d_rows(const float* input, double* output, int rows, int width,
                                   int stride);

static inline void cast_double_to_float_2t(const double* input, float* output, long cells) {
    if (cells >= 65536) {
        #pragma omp parallel for simd num_threads(4) schedule(static)
        for (long index = 0; index < cells; ++index) {
            output[index] = static_cast<float>(input[index]);
        }
    } else {
        #pragma GCC ivdep
        for (long index = 0; index < cells; ++index) {
            output[index] = static_cast<float>(input[index]);
        }
    }
}

static inline void convert_double_to_float_host(const double* input, float* output, long cells) {
    if (cells >= 65536) {
        lf_stream_d2f(input, output, cells);
    } else {
        #pragma GCC ivdep
        for (long index = 0; index < cells; ++index) {
            output[index] = static_cast<float>(input[index]);
        }
    }
}

static inline void convert_float_to_double_host(const float* input, double* output, long cells) {
    if (cells >= 65536) {
        #pragma omp parallel for simd num_threads(4) schedule(static)
        for (long index = 0; index < cells; ++index) {
            output[index] = static_cast<double>(input[index]);
        }
    } else {
        #pragma GCC ivdep
        for (long index = 0; index < cells; ++index) {
            output[index] = static_cast<double>(input[index]);
        }
    }
}

static inline void convert_double_to_float_padded_host(const double* input, float* output,
                                                       int rows, int width, int stride) {
    if (stride == width) {
        convert_double_to_float_host(input, output, static_cast<long>(rows) * width);
    } else if (static_cast<long>(rows) * width >= 65536) {
        lf_stream_d2f_rows(input, output, rows, width, stride);
    } else {
        for (int row = 0; row < rows; ++row) {
            const double* source = input + static_cast<long>(row) * width;
            float* destination = output + static_cast<long>(row) * stride;
            #pragma GCC ivdep
            for (int column = 0; column < width; ++column) {
                destination[column] = static_cast<float>(source[column]);
            }
        }
    }
}

static inline void convert_float_to_double_padded_host(const float* input, double* output,
                                                       int rows, int width, int stride) {
    if (stride == width) {
        convert_float_to_double_host(input, output, static_cast<long>(rows) * width);
    } else if (static_cast<long>(rows) * width >= 65536) {
        lf_stream_f2d_rows(input, output, rows, width, stride);
    } else {
        for (int row = 0; row < rows; ++row) {
            const float* source = input + static_cast<long>(row) * stride;
            double* destination = output + static_cast<long>(row) * width;
            #pragma GCC ivdep
            for (int column = 0; column < width; ++column) {
                destination[column] = static_cast<double>(source[column]);
            }
        }
    }
}

__global__ void widen_p32_kernel(const float* input, double* output, long cells) {
    const long index = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < cells) output[index] = static_cast<double>(input[index]);
}

extern "C" int lf_upload_p32(const double* host, float* device, long cells,
                             cudaStream_t copy, cudaStream_t main) {
    static float* staging[2] = {nullptr, nullptr};
    static long capacity = 0;
    static bool used[2] = {false, false};
    static cudaEvent_t finished[2] = {nullptr, nullptr};
    if (cells <= 0) return cudaSuccess;
    if (!finished[0]) {
        for (int slot = 0; slot < 2; ++slot) {
            cudaError_t status = cudaEventCreateWithFlags(&finished[slot], cudaEventDisableTiming);
            if (status) return status;
        }
    }
    const int chunks = cells >= 1000000 ? 8 : 4;
    long chunk_cells = (cells + chunks - 1) / chunks;
    if (chunk_cells > capacity) {
        for (int slot = 0; slot < 2; ++slot) {
            if (used[slot]) {
                cudaError_t status = cudaEventSynchronize(finished[slot]);
                if (status) return status;
                used[slot] = false;
            }
        }
        for (int slot = 0; slot < 2; ++slot) {
            if (staging[slot]) {
                cudaError_t status = cudaFreeHost(staging[slot]);
                if (status) return status;
                staging[slot] = nullptr;
            }
        }
        capacity = 0;
        for (int slot = 0; slot < 2; ++slot) {
            cudaError_t status = cudaMallocHost(
                reinterpret_cast<void**>(&staging[slot]), sizeof(float) * chunk_cells);
            if (status) return status;
        }
        capacity = chunk_cells;
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const long begin = static_cast<long>(chunk) * chunk_cells;
        if (begin >= cells) break;
        const long count = std::min(cells - begin, chunk_cells);
        const int slot = chunk & 1;
        if (used[slot]) {
            cudaError_t status = cudaEventSynchronize(finished[slot]);
            if (status) return status;
            used[slot] = false;
        }
        cast_double_to_float_2t(host + begin, staging[slot], count);
        cudaError_t status = cudaMemcpyAsync(device + begin, staging[slot], sizeof(float) * count,
                                             cudaMemcpyHostToDevice, copy);
        if (status) return status;
        status = cudaEventRecord(finished[slot], copy);
        if (status) return status;
        used[slot] = true;
        if (begin + count >= cells) {
            status = cudaStreamWaitEvent(main, finished[slot], 0);
            if (status) return status;
        }
    }
    return cudaSuccess;
}

extern "C" int lf_widen_p32(const float* input, double* output, long cells, cudaStream_t stream) {
    widen_p32_kernel<<<(cells + 255) / 256, 256, 0, stream>>>(input, output, cells);
    return cudaGetLastError();
}

extern "C" int lf_upload_f64(const double* host, double* device, long cells, cudaStream_t stream) {
    return static_cast<int>(cudaMemcpyAsync(device, host, sizeof(double) * cells,
                                            cudaMemcpyHostToDevice, stream));
}

extern "C" int lf_upload_coords(const long* host, long* device, long count, cudaStream_t stream) {
    return static_cast<int>(cudaMemcpyAsync(device, host, sizeof(long) * 2 * count,
                                            cudaMemcpyHostToDevice, stream));
}

template <bool Maximum>
__device__ __forceinline__ double warp_reduce(double value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double other = __shfl_down_sync(0xffffffffu, value, offset);
        value = Maximum ? fmax(value, other) : value + other;
    }
    return value;
}

template <bool Maximum>
__device__ __forceinline__ double block_reduce(double value, double* partials) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    value = warp_reduce<Maximum>(value);
    if (lane == 0) partials[warp] = value;
    __syncthreads();
    if (warp == 0) {
        const double identity = Maximum ? -INFINITY : 0.0;
        value = lane < blockDim.x / 32 ? partials[lane] : identity;
        value = warp_reduce<Maximum>(value);
        if (lane == 0) partials[0] = value;
    }
    __syncthreads();
    const double result = partials[0];
    if (Maximum) __syncthreads();
    return result;
}

template <bool Maximum>
__device__ __forceinline__ float block_reduce_float(float value, float* partials) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, value, offset);
        value = Maximum ? fmaxf(value, other) : value + other;
    }
    if (lane == 0) partials[warp] = value;
    __syncthreads();
    if (warp == 0) {
        const float identity = Maximum ? -INFINITY : 0.0f;
        value = lane < blockDim.x / 32 ? partials[lane] : identity;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(0xffffffffu, value, offset);
            value = Maximum ? fmaxf(value, other) : value + other;
        }
        if (lane == 0) partials[0] = value;
    }
    __syncthreads();
    return partials[0];
}

template <int Threads, int Values>
__global__ void __launch_bounds__(Threads) register_softmax(double* scores, int columns, double divisor) {
    __shared__ double partials[32];
    double* row = scores + static_cast<long>(blockIdx.x) * columns;
    double entries[Values];
    double largest = -INFINITY;
    #pragma unroll
    for (int index = 0; index < Values; ++index) {
        const int column = threadIdx.x + index * Threads;
        entries[index] = column < columns ? __ddiv_rn(row[column], divisor) : -INFINITY;
        largest = fmax(largest, entries[index]);
    }
    const double maximum = block_reduce<true>(largest, partials);
    double sum = 0.0;
    #pragma unroll
    for (int index = 0; index < Values; ++index) {
        entries[index] = exp(entries[index] - maximum);
        sum += entries[index];
    }
    const double inverse = 1.0 / block_reduce<false>(sum, partials);
    #pragma unroll
    for (int index = 0; index < Values; ++index) {
        const int column = threadIdx.x + index * Threads;
        if (column < columns) row[column] = entries[index] * inverse;
    }
}

__global__ void streaming_softmax(double* scores, int columns, double divisor) {
    __shared__ double partials[32];
    double* row = scores + static_cast<long>(blockIdx.x) * columns;
    double largest = -INFINITY;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        largest = fmax(largest, row[column]);
    }
    const double maximum = __ddiv_rn(block_reduce<true>(largest, partials), divisor);
    double sum = 0.0;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        const double weight = exp(__ddiv_rn(row[column], divisor) - maximum);
        row[column] = weight;
        sum += weight;
    }
    const double inverse = 1.0 / block_reduce<false>(sum, partials);
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        row[column] *= inverse;
    }
}

extern "C" int lf_softmax_rows(double* scores, int rows, int columns, double divisor, cudaStream_t stream) {
    if (columns <= 256 * 4) {
        register_softmax<256, 4><<<rows, 256, 0, stream>>>(scores, columns, divisor);
    } else if (columns <= 256 * 16) {
        register_softmax<256, 16><<<rows, 256, 0, stream>>>(scores, columns, divisor);
    } else if (columns <= 512 * 20) {
        register_softmax<512, 20><<<rows, 512, 0, stream>>>(scores, columns, divisor);
    } else if (columns <= 256 * 48) {
        register_softmax<256, 48><<<rows, 256, 0, stream>>>(scores, columns, divisor);
    } else {
        streaming_softmax<<<rows, 512, 0, stream>>>(scores, columns, divisor);
    }
    return cudaGetLastError();
}

__global__ void pack_factors(const double* queries, const float* points, half* joined, half* keys,
                             half* values, int count, int features, double* norms) {
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= count) return;
    double point_norm = 0.0;
    double query_norm = 0.0;
    for (int column = lane; column < features; column += 32) {
        const int source = row * features + column;
        const int offset = row * 3 * features + column;
        const double point = static_cast<double>(points[source]);
        const double query = queries[source];
        const half point_high = __double2half(point);
        const half query_high = __double2half(query);
        const half point_low = __double2half(point - __half2float(point_high));
        const half query_low = __double2half(query - __half2float(query_high));
        keys[offset] = point_low;
        keys[offset + features] = point_high;
        keys[offset + 2 * features] = point_high;
        joined[offset] = query_high;
        joined[offset + features] = query_low;
        joined[offset + 2 * features] = query_high;
        values[source] = point_high;
        point_norm = fma(point, point, point_norm);
        query_norm = fma(query, query, query_norm);
    }
    point_norm = warp_reduce<false>(point_norm);
    query_norm = warp_reduce<false>(query_norm);
    if (lane == 0) {
        const bool valid = point_norm >= 0.25 * features && point_norm <= 3.0 * features
                        && query_norm >= 2.25 * features && query_norm <= 225.0 * features;
        norms[row] = valid ? query_norm : -INFINITY;
    }
}

extern "C" int lf_pack(const double* queries, const float* points, half* joined, half* keys,
                       half* values, int count, int features, double* norms, cudaStream_t stream) {
    const int blocks = (count + 7) / 8;
    pack_factors<<<blocks, 256, 0, stream>>>(queries, points, joined, keys, values, count, features, norms);
    return cudaGetLastError();
}

__device__ __forceinline__ void mma_m8n8k4_rc(
    float d[8], const uint32_t a[2], const uint32_t b[2], const float c[8]) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%12,%13,%14,%15,%16,%17,%18,%19};\n"
        : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),
          "=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7])
        : "r"(a[0]),"r"(a[1]),"r"(b[0]),"r"(b[1]),
          "f"(c[0]),"f"(c[1]),"f"(c[2]),"f"(c[3]),
          "f"(c[4]),"f"(c[5]),"f"(c[6]),"f"(c[7]));
}

__device__ __forceinline__ void mma_m8n8k4_rr(
    float d[8], const uint32_t a[2], const uint32_t b[2], const float c[8]) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%12,%13,%14,%15,%16,%17,%18,%19};\n"
        : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),
          "=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7])
        : "r"(a[0]),"r"(a[1]),"r"(b[0]),"r"(b[1]),
          "f"(c[0]),"f"(c[1]),"f"(c[2]),"f"(c[3]),
          "f"(c[4]),"f"(c[5]),"f"(c[6]),"f"(c[7]));
}

__device__ __forceinline__ float fast_exp2_f(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t pack_h2_f(half x, half y) {
    half2 v = __halves2half2(x, y);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <int Mask>
__device__ __forceinline__ int swz8_f(int row, int col) {
    return ((col >> 3) ^ (row & Mask)) * 8 + (col & 7);
}

__global__ void zero_flag_kernel(int* flag) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *flag = 0;
}

__global__ void apply_ovf_gate_kernel(const int* ovf, int* valid) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && *ovf != 0) *valid = 0;
}

template <bool NeedPlo>
__global__ void pack_flash_v5_kernel(
    const double* __restrict__ queries, const float* __restrict__ points,
    half* __restrict__ Q_hi, half* __restrict__ Q_lo,
    half* __restrict__ P_hi, half* __restrict__ P_lo,
    int count, int features, double* __restrict__ norms) {
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= count) return;
    double point_norm = 0.0;
    double query_norm = 0.0;
    const int base = row * features;
    for (int col = lane; col < features; col += 32) {
        const int idx = base + col;
        const double p = static_cast<double>(points[idx]);
        const double q = queries[idx];
        const half ph = __double2half(p);
        const half qh = __double2half(q);
        Q_hi[idx] = qh;
        Q_lo[idx] = __double2half(q - __half2float(qh));
        P_hi[idx] = ph;
        if (NeedPlo) P_lo[idx] = __double2half(p - __half2float(ph));
        point_norm = fma(p, p, point_norm);
        query_norm = fma(q, q, query_norm);
    }
    point_norm = warp_reduce<false>(point_norm);
    query_norm = warp_reduce<false>(query_norm);
    if (lane == 0) {
        const bool ok = point_norm >= 0.25 * features && point_norm <= 3.0 * features
                     && query_norm >= 2.25 * features && query_norm <= 225.0 * features;
        norms[row] = ok ? query_norm : -INFINITY;
    }
}

template <int D, int BN, int ScoreSlices, int PresampleTiles, int MaxCands, int MinBlocks>
__global__ void __launch_bounds__(128, MinBlocks)
flash_v5b_nw1_prod(
    const half* __restrict__ Q_hi,
    const half* __restrict__ Q_lo,
    const half* __restrict__ P_hi,
    const half* __restrict__ P_lo,
    unsigned short* __restrict__ indices,
    int* __restrict__ lengths,
    double* __restrict__ totals,
    float* __restrict__ peaks,
    float* __restrict__ tail,
    int* __restrict__ overflow_flag,
    int N,
    float scale,
    float refine_dist,
    float tail_scale) {
    constexpr int BM = 64;
    constexpr int NTiles = BN / 16;
    constexpr int DTiles = D / 16;
    constexpr int DSwz = (D == 128) ? 7 : 3;
    constexpr int DVecs = D / 8;
    constexpr bool NeedPlo = (ScoreSlices == 3);

    extern __shared__ __align__(16) half smem[];
    half* Q_hi_s = smem;
    half* Q_lo_s = Q_hi_s + BM * D;
    half* P_hi_s = Q_lo_s + BM * D;
    half* P_lo_s = NeedPlo ? (P_hi_s + BN * D) : nullptr;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int t = lane & 3;
    const int h = (lane >> 4) & 1;
    const int m_off = (qp & 1) * 8;
    const int n_off = (qp >> 1) * 8;
    const int r_a = m_off + h * 4 + t;
    const int c_b_rc = n_off + h * 4 + t;
    const int r0_in = m_off + h * 4 + (t & 1);
    const int r1_in = r0_in + 2;
    const int c0_in = n_off + (t & 2);
    const bool is_r1 = (lane & 2) != 0;
    const bool is_n8 = (lane & 8) != 0;
    const int block_row0 = blockIdx.x * BM;
    const int gr0 = block_row0 + warp * 16 + r0_in;
    const int gr1 = block_row0 + warp * 16 + r1_in;
    int cnt0 = 0, cnt1 = 0;

    for (int idx = tid; idx < BM * DVecs; idx += 128) {
        int r = idx / DVecs;
        int c = (idx % DVecs) * 8;
        int gr = block_row0 + r;
        int dst = r * D + swz8_f<DSwz>(r, c);
        if (gr < N) {
            *reinterpret_cast<int4*>(Q_hi_s + dst) = *reinterpret_cast<const int4*>(Q_hi + long(gr) * D + c);
            *reinterpret_cast<int4*>(Q_lo_s + dst) = *reinterpret_cast<const int4*>(Q_lo + long(gr) * D + c);
        } else {
            int4 z = make_int4(0,0,0,0);
            *reinterpret_cast<int4*>(Q_hi_s + dst) = z;
            *reinterpret_cast<int4*>(Q_lo_s + dst) = z;
        }
    }
    __syncthreads();

    const half* Qw_hi = Q_hi_s + warp * 16 * D;
    const half* Qw_lo = Q_lo_s + warp * 16 * D;
    const float scale_l2e = scale * 1.4426950408889634f;
    const float dist_unscaled = refine_dist / scale;

    float m_run0 = -1e30f, m_run1 = -1e30f;
    if (PresampleTiles > 0) {
        const int n_tiles_total = (N + BN - 1) / BN;
        const int step_tiles = max(1, n_tiles_total / PresampleTiles);
        for (int ti = 0; ti < PresampleTiles; ++ti) {
            const int j0 = (ti * step_tiles) * BN;
            if (j0 >= N) break;
            for (int idx = tid; idx < BN * DVecs; idx += 128) {
                int r = idx / DVecs;
                int c = (idx % DVecs) * 8;
                int gk = j0 + r;
                int dst = r * D + swz8_f<DSwz>(r, c);
                *reinterpret_cast<int4*>(P_hi_s + dst) =
                    (gk < N) ? *reinterpret_cast<const int4*>(P_hi + long(gk) * D + c) : make_int4(0,0,0,0);
            }
            __syncthreads();
            float S[NTiles][8];
            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt)
                #pragma unroll
                for (int e = 0; e < 8; ++e) S[nt][e] = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < D; k0 += 4) {
                int ks = swz8_f<DSwz>(r_a, k0);
                uint32_t a_hi[2] = {
                    *reinterpret_cast<const uint32_t*>(Qw_hi + r_a * D + ks),
                    *reinterpret_cast<const uint32_t*>(Qw_hi + r_a * D + ks + 2)
                };
                #pragma unroll
                for (int nt = 0; nt < NTiles; ++nt) {
                    int pr = nt * 16 + c_b_rc;
                    int ps = pr * D + swz8_f<DSwz>(pr, k0);
                    uint32_t b_hi[2] = {
                        *reinterpret_cast<const uint32_t*>(P_hi_s + ps),
                        *reinterpret_cast<const uint32_t*>(P_hi_s + ps + 2)
                    };
                    mma_m8n8k4_rc(S[nt], a_hi, b_hi, S[nt]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                int cb = j0 + nt * 16 + c0_in;
                if (cb + 0 < N) { m_run0 = fmaxf(m_run0, S[nt][0]); m_run1 = fmaxf(m_run1, S[nt][2]); }
                if (cb + 1 < N) { m_run0 = fmaxf(m_run0, S[nt][1]); m_run1 = fmaxf(m_run1, S[nt][3]); }
                if (cb + 4 < N) { m_run0 = fmaxf(m_run0, S[nt][4]); m_run1 = fmaxf(m_run1, S[nt][6]); }
                if (cb + 5 < N) { m_run0 = fmaxf(m_run0, S[nt][5]); m_run1 = fmaxf(m_run1, S[nt][7]); }
            }
            __syncthreads();
        }
        m_run0 = fmaxf(m_run0, __shfl_xor_sync(0xffffffffu, m_run0, 2));
        m_run0 = fmaxf(m_run0, __shfl_xor_sync(0xffffffffu, m_run0, 8));
        m_run1 = fmaxf(m_run1, __shfl_xor_sync(0xffffffffu, m_run1, 2));
        m_run1 = fmaxf(m_run1, __shfl_xor_sync(0xffffffffu, m_run1, 8));
    }

    float O[DTiles][8];
    #pragma unroll
    for (int di = 0; di < DTiles; ++di)
        #pragma unroll
        for (int e = 0; e < 8; ++e) O[di][e] = 0.0f;
    double l0 = 0.0, l1 = 0.0;

    const int num_tiles = (N + BN - 1) / BN;
    for (int t_idx = 0; t_idx < num_tiles; ++t_idx) {
        const int j0 = t_idx * BN;
        for (int idx = tid; idx < BN * DVecs; idx += 128) {
            int r = idx / DVecs;
            int c = (idx % DVecs) * 8;
            int gk = j0 + r;
            int dst = r * D + swz8_f<DSwz>(r, c);
            *reinterpret_cast<int4*>(P_hi_s + dst) =
                (gk < N) ? *reinterpret_cast<const int4*>(P_hi + long(gk) * D + c) : make_int4(0,0,0,0);
            if (NeedPlo) {
                *reinterpret_cast<int4*>(P_lo_s + dst) =
                    (gk < N) ? *reinterpret_cast<const int4*>(P_lo + long(gk) * D + c) : make_int4(0,0,0,0);
            }
        }
        __syncthreads();

        float S_hi[NTiles][8];
        float S_lo[NTiles][8];
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt)
            #pragma unroll
            for (int e = 0; e < 8; ++e) { S_hi[nt][e] = 0.0f; S_lo[nt][e] = 0.0f; }

        #pragma unroll
        for (int k0 = 0; k0 < D; k0 += 4) {
            int ks = swz8_f<DSwz>(r_a, k0);
            uint32_t a_hi[2] = {
                *reinterpret_cast<const uint32_t*>(Qw_hi + r_a * D + ks),
                *reinterpret_cast<const uint32_t*>(Qw_hi + r_a * D + ks + 2)
            };
            uint32_t a_lo[2] = {
                *reinterpret_cast<const uint32_t*>(Qw_lo + r_a * D + ks),
                *reinterpret_cast<const uint32_t*>(Qw_lo + r_a * D + ks + 2)
            };
            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) {
                int pr = nt * 16 + c_b_rc;
                int ps = pr * D + swz8_f<DSwz>(pr, k0);
                uint32_t b_hi[2] = {
                    *reinterpret_cast<const uint32_t*>(P_hi_s + ps),
                    *reinterpret_cast<const uint32_t*>(P_hi_s + ps + 2)
                };
                mma_m8n8k4_rc(S_hi[nt], a_hi, b_hi, S_hi[nt]);
                mma_m8n8k4_rc(S_lo[nt], a_lo, b_hi, S_lo[nt]);
                if (NeedPlo) {
                    uint32_t b_lo[2] = {
                        *reinterpret_cast<const uint32_t*>(P_lo_s + ps),
                        *reinterpret_cast<const uint32_t*>(P_lo_s + ps + 2)
                    };
                    mma_m8n8k4_rc(S_lo[nt], a_hi, b_lo, S_lo[nt]);
                }
            }
        }

        float tm0 = m_run0, tm1 = m_run1;
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) S_hi[nt][e] += S_lo[nt][e];
            int cb = j0 + nt * 16 + c0_in;
            if (cb + 0 < N) { tm0 = fmaxf(tm0, S_hi[nt][0]); tm1 = fmaxf(tm1, S_hi[nt][2]); }
            if (cb + 1 < N) { tm0 = fmaxf(tm0, S_hi[nt][1]); tm1 = fmaxf(tm1, S_hi[nt][3]); }
            if (cb + 4 < N) { tm0 = fmaxf(tm0, S_hi[nt][4]); tm1 = fmaxf(tm1, S_hi[nt][6]); }
            if (cb + 5 < N) { tm0 = fmaxf(tm0, S_hi[nt][5]); tm1 = fmaxf(tm1, S_hi[nt][7]); }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 8));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 8));

        if (tm0 > m_run0) {
            if (m_run0 > -1e29f) {
                float a0 = fast_exp2_f((m_run0 - tm0) * scale_l2e);
                l0 *= double(a0);
                #pragma unroll
                for (int di = 0; di < DTiles; ++di) { O[di][0] *= a0; O[di][1] *= a0; O[di][4] *= a0; O[di][5] *= a0; }
            }
            m_run0 = tm0;
        }
        if (tm1 > m_run1) {
            if (m_run1 > -1e29f) {
                float a1 = fast_exp2_f((m_run1 - tm1) * scale_l2e);
                l1 *= double(a1);
                #pragma unroll
                for (int di = 0; di < DTiles; ++di) { O[di][2] *= a1; O[di][3] *= a1; O[di][6] *= a1; O[di][7] *= a1; }
            }
            m_run1 = tm1;
        }

        const float th0 = m_run0 - dist_unscaled;
        const float th1 = m_run1 - dist_unscaled;
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            const int gc = j0 + nt * 16 + c0_in;
            float w00=0,w01=0,w04=0,w05=0,w10=0,w11=0,w14=0,w15=0;
            bool i00 = (gc + 0 < N) && (S_hi[nt][0] >= th0);
            bool i01 = (gc + 1 < N) && (S_hi[nt][1] >= th0);
            bool i04 = (gc + 4 < N) && (S_hi[nt][4] >= th0);
            bool i05 = (gc + 5 < N) && (S_hi[nt][5] >= th0);
            bool i10 = (gc + 0 < N) && (S_hi[nt][2] >= th1);
            bool i11 = (gc + 1 < N) && (S_hi[nt][3] >= th1);
            bool i14 = (gc + 4 < N) && (S_hi[nt][6] >= th1);
            bool i15 = (gc + 5 < N) && (S_hi[nt][7] >= th1);
            int c0 = i00 + i01 + i04 + i05;
            int c1 = i10 + i11 + i14 + i15;
            if (__any_sync(0xffffffffu, (c0 | c1) != 0)) {
                int c0_x2 = __shfl_xor_sync(0xffffffffu, c0, 2);
                int p0 = c0 + c0_x2;
                int p0_x8 = __shfl_xor_sync(0xffffffffu, p0, 8);
                int tot0 = p0 + p0_x8;
                int pos0 = cnt0 + ((lane & 2) ? c0_x2 : 0) + ((lane & 8) ? p0_x8 : 0);
                cnt0 += tot0;
                if (c0 && gr0 < N) {
                    if (cnt0 <= MaxCands) {
                        long base = long(gr0) * MaxCands;
                        if (i00) indices[base + pos0++] = (unsigned short)(gc + 0);
                        if (i01) indices[base + pos0++] = (unsigned short)(gc + 1);
                        if (i04) indices[base + pos0++] = (unsigned short)(gc + 4);
                        if (i05) indices[base + pos0++] = (unsigned short)(gc + 5);
                    } else atomicExch(overflow_flag, 1);
                }
                int c1_x2 = __shfl_xor_sync(0xffffffffu, c1, 2);
                int p1 = c1 + c1_x2;
                int p1_x8 = __shfl_xor_sync(0xffffffffu, p1, 8);
                int tot1 = p1 + p1_x8;
                int pos1 = cnt1 + ((lane & 2) ? c1_x2 : 0) + ((lane & 8) ? p1_x8 : 0);
                cnt1 += tot1;
                if (c1 && gr1 < N) {
                    if (cnt1 <= MaxCands) {
                        long base = long(gr1) * MaxCands;
                        if (i10) indices[base + pos1++] = (unsigned short)(gc + 0);
                        if (i11) indices[base + pos1++] = (unsigned short)(gc + 1);
                        if (i14) indices[base + pos1++] = (unsigned short)(gc + 4);
                        if (i15) indices[base + pos1++] = (unsigned short)(gc + 5);
                    } else atomicExch(overflow_flag, 1);
                }
            }
            if (!i00 && gc + 0 < N) w00 = fast_exp2_f((S_hi[nt][0] - m_run0) * scale_l2e);
            if (!i01 && gc + 1 < N) w01 = fast_exp2_f((S_hi[nt][1] - m_run0) * scale_l2e);
            if (!i04 && gc + 4 < N) w04 = fast_exp2_f((S_hi[nt][4] - m_run0) * scale_l2e);
            if (!i05 && gc + 5 < N) w05 = fast_exp2_f((S_hi[nt][5] - m_run0) * scale_l2e);
            if (!i10 && gc + 0 < N) w10 = fast_exp2_f((S_hi[nt][2] - m_run1) * scale_l2e);
            if (!i11 && gc + 1 < N) w11 = fast_exp2_f((S_hi[nt][3] - m_run1) * scale_l2e);
            if (!i14 && gc + 4 < N) w14 = fast_exp2_f((S_hi[nt][6] - m_run1) * scale_l2e);
            if (!i15 && gc + 5 < N) w15 = fast_exp2_f((S_hi[nt][7] - m_run1) * scale_l2e);
            l0 += double(w00 + w01 + w04 + w05);
            l1 += double(w10 + w11 + w14 + w15);

            uint32_t pk0 = pack_h2_f(__float2half_rn(w00 * tail_scale), __float2half_rn(w01 * tail_scale));
            uint32_t pk1 = pack_h2_f(__float2half_rn(w04 * tail_scale), __float2half_rn(w05 * tail_scale));
            uint32_t pk2 = pack_h2_f(__float2half_rn(w10 * tail_scale), __float2half_rn(w11 * tail_scale));
            uint32_t pk3 = pack_h2_f(__float2half_rn(w14 * tail_scale), __float2half_rn(w15 * tail_scale));
            uint32_t recv_lo = __shfl_xor_sync(0xffffffffu, is_r1 ? pk0 : pk2, 2);
            uint32_t recv_hi = __shfl_xor_sync(0xffffffffu, is_r1 ? pk1 : pk3, 2);
            uint32_t g0_a0 = is_r1 ? recv_lo : pk0, g0_a1 = is_r1 ? pk2 : recv_lo;
            uint32_t g1_a0 = is_r1 ? recv_hi : pk1, g1_a1 = is_r1 ? pk3 : recv_hi;
            uint32_t o_g0_a0 = __shfl_xor_sync(0xffffffffu, g0_a0, 8);
            uint32_t o_g0_a1 = __shfl_xor_sync(0xffffffffu, g0_a1, 8);
            uint32_t o_g1_a0 = __shfl_xor_sync(0xffffffffu, g1_a0, 8);
            uint32_t o_g1_a1 = __shfl_xor_sync(0xffffffffu, g1_a1, 8);
            uint32_t a_k[4][2] = {
                {is_n8 ? o_g0_a0 : g0_a0, is_n8 ? o_g0_a1 : g0_a1},
                {is_n8 ? o_g1_a0 : g1_a0, is_n8 ? o_g1_a1 : g1_a1},
                {is_n8 ? g0_a0 : o_g0_a0, is_n8 ? g0_a1 : o_g0_a1},
                {is_n8 ? g1_a0 : o_g1_a0, is_n8 ? g1_a1 : o_g1_a1},
            };
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                int kb = nt * 16 + kk * 4 + t;
                #pragma unroll
                for (int di = 0; di < DTiles; ++di) {
                    int cb = di * 16 + n_off + h * 4;
                    int ps = kb * D + swz8_f<DSwz>(kb, cb);
                    uint32_t b_hi[2] = {
                        *reinterpret_cast<const uint32_t*>(P_hi_s + ps),
                        *reinterpret_cast<const uint32_t*>(P_hi_s + ps + 2)
                    };
                    mma_m8n8k4_rr(O[di], a_k[kk], b_hi, O[di]);
                }
            }
        }
        __syncthreads();
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 8);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 8);
    if ((lane & 10) == 0) {
        if (gr0 < N) { totals[gr0] = l0; peaks[gr0] = m_run0; lengths[gr0] = min(cnt0, MaxCands); }
        if (gr1 < N) { totals[gr1] = l1; peaks[gr1] = m_run1; lengths[gr1] = min(cnt1, MaxCands); }
    }
    const float inv_ts = 1.0f / tail_scale;
    #pragma unroll
    for (int di = 0; di < DTiles; ++di) {
        int col = di * 16 + c0_in;
        if (gr0 < N) {
            tail[long(gr0) * D + col + 0] = O[di][0] * inv_ts;
            tail[long(gr0) * D + col + 1] = O[di][1] * inv_ts;
            tail[long(gr0) * D + col + 4] = O[di][4] * inv_ts;
            tail[long(gr0) * D + col + 5] = O[di][5] * inv_ts;
        }
        if (gr1 < N) {
            tail[long(gr1) * D + col + 0] = O[di][2] * inv_ts;
            tail[long(gr1) * D + col + 1] = O[di][3] * inv_ts;
            tail[long(gr1) * D + col + 4] = O[di][6] * inv_ts;
            tail[long(gr1) * D + col + 5] = O[di][7] * inv_ts;
        }
    }
}

template <int D, int RefWarps, int MaxCands>
__global__ void __launch_bounds__(32 * RefWarps)
refine_v5_prod(const double* __restrict__ queries, const float* __restrict__ points,
               const unsigned short* __restrict__ indices, const int* __restrict__ lengths,
               const double* __restrict__ totals, const float* __restrict__ peaks,
               const float* __restrict__ tail, double* __restrict__ energy, double scale) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int length = min(lengths[row], MaxCands);
    const float peak = peaks[row];
    const unsigned short* row_idx = indices + long(row) * MaxCands;
    __shared__ float partials[RefWarps][D];
    __shared__ double sums[RefWarps];
    double sum = 0.0;

    if (D == 128) {
        const double* qr = queries + long(row) * 128 + lane * 4;
        double q0 = __ldcs(qr + 0), q1 = __ldcs(qr + 1), q2 = __ldcs(qr + 2), q3 = __ldcs(qr + 3);
        float r0=0,r1=0,r2=0,r3=0;
        int off = warp;
        if (off < length) {
            int k0 = row_idx[off];
            float4 p0 = *reinterpret_cast<const float4*>(points + long(k0) * 128 + lane * 4);
            for (; off + RefWarps < length; off += RefWarps) {
                int k1 = row_idx[off + RefWarps];
                float4 p1 = *reinterpret_cast<const float4*>(points + long(k1) * 128 + lane * 4);
                double dot = fma(q0, double(p0.x), fma(q1, double(p0.y), fma(q2, double(p0.z), q3 * double(p0.w))));
                #pragma unroll
                for (int sh = 16; sh; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);
                float w = __expf(float((dot - peak) * scale));
                sum += double(w);
                r0 = fmaf(w, p0.x, r0); r1 = fmaf(w, p0.y, r1); r2 = fmaf(w, p0.z, r2); r3 = fmaf(w, p0.w, r3);
                p0 = p1;
            }
            double dot = fma(q0, double(p0.x), fma(q1, double(p0.y), fma(q2, double(p0.z), q3 * double(p0.w))));
            #pragma unroll
            for (int sh = 16; sh; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);
            float w = __expf(float((dot - peak) * scale));
            sum += double(w);
            r0 = fmaf(w, p0.x, r0); r1 = fmaf(w, p0.y, r1); r2 = fmaf(w, p0.z, r2); r3 = fmaf(w, p0.w, r3);
        }
        if (lane == 0) sums[warp] = sum;
        partials[warp][lane*4+0] = r0; partials[warp][lane*4+1] = r1;
        partials[warp][lane*4+2] = r2; partials[warp][lane*4+3] = r3;
        __syncthreads();
        if (warp == 0) {
            double denom = totals[row];
            #pragma unroll
            for (int p = 0; p < RefWarps; ++p) denom += sums[p];
            float4 t4 = *reinterpret_cast<const float4*>(tail + long(row) * 128 + lane * 4);
            float v0=t4.x, v1=t4.y, v2=t4.z, v3=t4.w;
            #pragma unroll
            for (int p = 0; p < RefWarps; ++p) {
                v0 += partials[p][lane*4+0]; v1 += partials[p][lane*4+1];
                v2 += partials[p][lane*4+2]; v3 += partials[p][lane*4+3];
            }
            double sq = fma(double(v0), double(v0), fma(double(v1), double(v1), fma(double(v2), double(v2), double(v3)*double(v3))));
            #pragma unroll
            for (int sh = 16; sh; sh >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, sh);
            if (lane == 0) energy[row] = sq / (denom * denom);
        }
    } else {
        constexpr int W = D / 32;
        double q[W]; float res[W];
        #pragma unroll
        for (int i = 0; i < W; ++i) { q[i] = __ldcs(queries + long(row) * D + lane + i * 32); res[i] = 0.0f; }
        int off = warp;
        if (off < length) {
            int k0 = row_idx[off]; float el0[W];
            #pragma unroll
            for (int i = 0; i < W; ++i) el0[i] = points[long(k0) * D + lane + i * 32];
            for (; off + RefWarps < length; off += RefWarps) {
                int k1 = row_idx[off + RefWarps]; float el1[W];
                #pragma unroll
                for (int i = 0; i < W; ++i) el1[i] = points[long(k1) * D + lane + i * 32];
                double dot = 0.0;
                #pragma unroll
                for (int i = 0; i < W; ++i) dot = fma(q[i], double(el0[i]), dot);
                #pragma unroll
                for (int sh = 16; sh; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);
                float w = __expf(float((dot - peak) * scale));
                sum += double(w);
                #pragma unroll
                for (int i = 0; i < W; ++i) { res[i] = fmaf(w, el0[i], res[i]); el0[i] = el1[i]; }
            }
            double dot = 0.0;
            #pragma unroll
            for (int i = 0; i < W; ++i) dot = fma(q[i], double(el0[i]), dot);
            #pragma unroll
            for (int sh = 16; sh; sh >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, sh);
            float w = __expf(float((dot - peak) * scale));
            sum += double(w);
            #pragma unroll
            for (int i = 0; i < W; ++i) res[i] = fmaf(w, el0[i], res[i]);
        }
        if (lane == 0) sums[warp] = sum;
        #pragma unroll
        for (int i = 0; i < W; ++i) partials[warp][lane + i * 32] = res[i];
        __syncthreads();
        if (warp == 0) {
            double denom = totals[row];
            #pragma unroll
            for (int p = 0; p < RefWarps; ++p) denom += sums[p];
            double sq = 0.0;
            #pragma unroll
            for (int i = 0; i < W; ++i) {
                int f = lane + i * 32; float v = tail[long(row) * D + f];
                #pragma unroll
                for (int p = 0; p < RefWarps; ++p) v += partials[p][f];
                sq = fma(double(v), double(v), sq);
            }
            #pragma unroll
            for (int sh = 16; sh; sh >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, sh);
            if (lane == 0) energy[row] = sq / (denom * denom);
        }
    }
}

extern "C" int lf_pack_flash_v5(const double* queries, const float* points32,
                                half* Q_hi, half* Q_lo, half* P_hi, half* P_lo,
                                int count, int features, double* norms, cudaStream_t stream) {
    const int blocks = (count + 7) / 8;
    if (features == 96) {
        pack_flash_v5_kernel<true><<<blocks, 256, 0, stream>>>(
            queries, points32, Q_hi, Q_lo, P_hi, P_lo, count, features, norms);
    } else {
        pack_flash_v5_kernel<false><<<blocks, 256, 0, stream>>>(
            queries, points32, Q_hi, Q_lo, P_hi, P_lo, count, features, norms);
    }
    return cudaGetLastError();
}

extern "C" int lf_flash_v5(const double* queries, const float* points32,
                           const half* Q_hi, const half* Q_lo, const half* P_hi, const half* P_lo,
                           unsigned short* indices, int* lengths, double* totals, float* peaks,
                           float* tail, int* ovf, int* valid, double* energy,
                           int count, int features, cudaStream_t stream) {
    static bool configured[3] = {false, false, false};
    const int blocks = (count + 63) / 64;
    const float scale_f = 1.0f / sqrtf(static_cast<float>(features));
    const double scale_d = 1.0 / sqrt(static_cast<double>(features));
    constexpr float TailScaleV5 = 1048576.0f;
    zero_flag_kernel<<<1, 1, 0, stream>>>(ovf);
    if (features == 128) {
        constexpr size_t smem = sizeof(half) * (128 * 128 + 64 * 128);
        if (!configured[0]) {
            cudaFuncSetAttribute(flash_v5b_nw1_prod<128, 64, 2, 16, 2048, 2>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
            cudaFuncSetAttribute(flash_v5b_nw1_prod<128, 64, 2, 16, 2048, 2>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            configured[0] = true;
        }
        flash_v5b_nw1_prod<128, 64, 2, 16, 2048, 2><<<blocks, 128, smem, stream>>>(
            Q_hi, Q_lo, P_hi, P_lo, indices, lengths, totals, peaks, tail, ovf,
            count, scale_f, 8.5f, TailScaleV5);
        refine_v5_prod<128, 8, 2048><<<count, 256, 0, stream>>>(
            queries, points32, indices, lengths, totals, peaks, tail, energy, scale_d);
    } else if (features == 96) {
        constexpr size_t smem = sizeof(half) * (128 * 96 + 32 * 96 + 32 * 96);
        if (!configured[1]) {
            cudaFuncSetAttribute(flash_v5b_nw1_prod<96, 32, 3, 16, 512, 2>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
            cudaFuncSetAttribute(flash_v5b_nw1_prod<96, 32, 3, 16, 512, 2>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            configured[1] = true;
        }
        flash_v5b_nw1_prod<96, 32, 3, 16, 512, 2><<<blocks, 128, smem, stream>>>(
            Q_hi, Q_lo, P_hi, P_lo, indices, lengths, totals, peaks, tail, ovf,
            count, scale_f, 5.5f, TailScaleV5);
        refine_v5_prod<96, 4, 512><<<count, 128, 0, stream>>>(
            queries, points32, indices, lengths, totals, peaks, tail, energy, scale_d);
    } else if (features == 64) {
        constexpr size_t smem = sizeof(half) * (128 * 64 + 64 * 64);
        if (!configured[2]) {
            cudaFuncSetAttribute(flash_v5b_nw1_prod<64, 64, 2, 16, 2048, 2>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
            cudaFuncSetAttribute(flash_v5b_nw1_prod<64, 64, 2, 16, 2048, 2>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            configured[2] = true;
        }
        flash_v5b_nw1_prod<64, 64, 2, 16, 2048, 2><<<blocks, 128, smem, stream>>>(
            Q_hi, Q_lo, P_hi, P_lo, indices, lengths, totals, peaks, tail, ovf,
            count, scale_f, 8.5f, TailScaleV5);
        refine_v5_prod<64, 8, 2048><<<count, 256, 0, stream>>>(
            queries, points32, indices, lengths, totals, peaks, tail, energy, scale_d);
    } else {
        return cudaErrorInvalidValue;
    }
    apply_ovf_gate_kernel<<<1, 1, 0, stream>>>(ovf, valid);
    return cudaGetLastError();
}

__global__ void check_inputs(const double* norms, const double* gram, int count, int features, int* valid) {
    __shared__ double partials[4][8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    double norm_sum = 0.0;
    double gram_sum = 0.0;
    double gram_square = 0.0;
    double trace = 0.0;
    for (int index = threadIdx.x; index < count; index += blockDim.x) {
        norm_sum += norms[index];
    }
    const int entries = features * features;
    for (int index = threadIdx.x; index < entries; index += blockDim.x) {
        const double value = gram[index];
        gram_sum += value;
        gram_square += value * value;
        if (index % (features + 1) == 0) trace += value;
    }
    norm_sum = warp_reduce<false>(norm_sum);
    gram_sum = warp_reduce<false>(gram_sum);
    gram_square = warp_reduce<false>(gram_square);
    trace = warp_reduce<false>(trace);
    if (lane == 0) {
        partials[0][warp] = norm_sum;
        partials[1][warp] = gram_sum;
        partials[2][warp] = gram_square;
        partials[3][warp] = trace;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double totals[4] = {0.0, 0.0, 0.0, 0.0};
        for (int part = 0; part < 8; ++part) {
            totals[0] += partials[0][part];
            totals[1] += partials[1][part];
            totals[2] += partials[2][part];
            totals[3] += partials[3][part];
        }
        const double mean_norm = totals[0] / count;
        const double bias = totals[1] / (static_cast<double>(count) * count);
        const double spread = totals[2] * (0.5 * features);
        const bool ok = mean_norm >= 16.0 * features
                     && bias < 8.0 * features / count
                     && spread <= totals[3] * totals[3];
        valid[0] = ok ? 1 : 0;
    }
}

extern "C" int lf_check(const double* norms, const double* gram, int count, int features,
                        int* valid, cudaStream_t stream) {
    check_inputs<<<1, 256, 0, stream>>>(norms, gram, count, features, valid);
    return cudaGetLastError();
}

extern "C" int lf_gemm(cublasHandle_t handle, const half* left, const half* right, float* output,
                       int rows, int columns, int inner, int transpose) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasGemmAlgo_t algo = inner >= 384
        ? CUBLAS_GEMM_ALGO13_TENSOR_OP : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    if (!transpose) {
        algo = columns <= 96 ? CUBLAS_GEMM_ALGO1_TENSOR_OP : CUBLAS_GEMM_ALGO0_TENSOR_OP;
    }
    return cublasGemmEx(handle, transpose ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, columns, rows, inner,
                        &alpha, right, CUDA_R_16F, transpose ? inner : columns, left, CUDA_R_16F, inner,
                        &beta, output, CUDA_R_32F, columns, CUBLAS_COMPUTE_32F, algo);
}

extern "C" int lf_gemm_stream(cublasHandle_t handle, cudaStream_t stream, const half* left,
                              const half* right, float* output, int rows, int columns, int inner,
                              int transpose) {
    const cublasStatus_t status = cublasSetStream(handle, stream);
    if (status != CUBLAS_STATUS_SUCCESS) return static_cast<int>(status);
    return lf_gemm(handle, left, right, output, rows, columns, inner, transpose);
}

extern "C" int lf_set_blas_stream(cublasHandle_t handle, cudaStream_t stream) {
    return static_cast<int>(cublasSetStream(handle, stream));
}

__global__ void small_attention_energy(const double* __restrict__ scores,
                                       const double* __restrict__ points,
                                       double* __restrict__ energy, int count, int features,
                                       double divisor) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    __shared__ double partials[32];
    extern __shared__ double shared[];
    double* weights = shared;
    double* feature_partials = shared + count;
    const double* row_scores = scores + static_cast<long>(row) * count;

    double local_max = -INFINITY;
    for (int column = tid; column < count; column += threads) {
        local_max = fmax(local_max, row_scores[column]);
    }
    const double peak = block_reduce<true>(local_max, partials);
    double total = 0.0;
    for (int column = tid; column < count; column += threads) {
        const double weight = exp(__ddiv_rn(row_scores[column], divisor)
                                  - __ddiv_rn(peak, divisor));
        weights[column] = weight;
        total += weight;
    }
    const double denominator = block_reduce<false>(total, partials);
    const int groups = threads / features;
    const int group = tid / features;
    const int feature = tid - group * features;
    if (group < groups) {
        double accumulator = 0.0;
        for (int column = group; column < count; column += groups) {
            accumulator = fma(weights[column],
                              points[static_cast<long>(column) * features + feature],
                              accumulator);
        }
        feature_partials[group * features + feature] = accumulator;
    }
    __syncthreads();
    double squared = 0.0;
    for (int column = tid; column < features; column += threads) {
        double value = 0.0;
        for (int part = 0; part < groups; ++part) {
            value += feature_partials[part * features + column];
        }
        value /= denominator;
        squared = fma(value, value, squared);
    }
    const double result = block_reduce<false>(squared, partials);
    if (tid == 0) energy[row] = result;
}

extern "C" int lf_small_attention(const double* points_host, const double* matrix_host,
                                  double* points, double* matrix, double* queries, double* scores,
                                  double* energy, int count, int features, double divisor,
                                  void* handle_ptr, cudaStream_t stream) {
    if (count <= 0 || features <= 0 || features > 128) return cudaErrorInvalidValue;
    cudaError_t status = cudaMemcpyAsync(
        points, points_host, sizeof(double) * static_cast<long>(count) * features,
        cudaMemcpyHostToDevice, stream);
    if (status) return status;
    status = cudaMemcpyAsync(
        matrix, matrix_host, sizeof(double) * static_cast<long>(features) * features,
        cudaMemcpyHostToDevice, stream);
    if (status) return status;
    cublasHandle_t handle = static_cast<cublasHandle_t>(handle_ptr);
    cublasStatus_t blas = cublasSetStream(handle, stream);
    if (blas != CUBLAS_STATUS_SUCCESS) return static_cast<int>(blas);
    const double one = 1.0;
    const double zero = 0.0;
    blas = cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, features, count, features,
                       &one, matrix, features, points, features, &zero, queries, features);
    if (blas != CUBLAS_STATUS_SUCCESS) return static_cast<int>(blas);
    blas = cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, count, count, features,
                       &one, points, features, queries, features, &zero, scores, count);
    if (blas != CUBLAS_STATUS_SUCCESS) return static_cast<int>(blas);
    const size_t shared = sizeof(double) * (static_cast<size_t>(count) + 128);
    small_attention_energy<<<count, 128, shared, stream>>>(scores, points, energy, count, features, divisor);
    return cudaGetLastError();
}

constexpr float TailScale = 1048576.0f;

template <int Slots>
__global__ void __launch_bounds__(512)
partition_scores(const float* scores, half* weights, unsigned short* indices, int* lengths,
                 double* totals, float* peaks, int count, float scale, float refine_distance) {
    const int row = blockIdx.x;
    const int base = row * count;
    const int lane = threadIdx.x & 31;
    __shared__ double partials[32];
    __shared__ int found;
    if (threadIdx.x == 0) found = 0;
    float entries[Slots];
    float top = -INFINITY;
    #pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
        const int column = threadIdx.x + slot * 512;
        entries[slot] = column < count ? scores[base + column] : -INFINITY;
        top = fmaxf(top, entries[slot]);
    }
    const float peak = block_reduce<true>(top, partials);
    const float threshold = peak - refine_distance / scale;
    double total = 0.0;
    #pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
        const int column = threadIdx.x + slot * 512;
        const bool important = entries[slot] >= threshold && column < count;
        const unsigned mask = __ballot_sync(0xffffffffu, important);
        if (mask != 0u) {
            int offset = lane == 0 ? atomicAdd(&found, __popc(mask)) : 0;
            offset = __shfl_sync(0xffffffffu, offset, 0);
            if (important) {
                const unsigned preceding = (1u << lane) - 1u;
                indices[base + offset + __popc(mask & preceding)] = static_cast<unsigned short>(column);
            }
        }
        const float value = important ? 0.0f : __expf((entries[slot] - peak) * scale);
        total += value;
        if (column < count) weights[base + column] = __float2half_rn(value * TailScale);
    }
    const double sum = block_reduce<false>(total, partials);
    if (threadIdx.x == 0) {
        peaks[row] = peak;
        totals[row] = sum;
        lengths[row] = found;
    }
}

template <int Slots, int Threads = 512, int MinBlocks = 1>
__global__ void __launch_bounds__(Threads, MinBlocks)
partition_scores_vec(const float* scores, half* weights, unsigned short* indices, int* lengths,
                     double* totals, float* peaks, int count, float scale, float refine_distance) {
    const int row = blockIdx.x;
    const int base = row * count;
    const int groups = count >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(scores + base);
    const int lane = threadIdx.x & 31;
    __shared__ double partials[32];
    __shared__ float peak_partials[32];
    __shared__ int found;
    if (threadIdx.x == 0) found = 0;
    float entries[Slots][4];
    float top = -INFINITY;
    #pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
        const int group = threadIdx.x + slot * Threads;
        if (group < groups) {
            const float4 value = row4[group];
            entries[slot][0] = value.x;
            entries[slot][1] = value.y;
            entries[slot][2] = value.z;
            entries[slot][3] = value.w;
            top = fmaxf(top, fmaxf(fmaxf(value.x, value.y), fmaxf(value.z, value.w)));
        } else {
            entries[slot][0] = -INFINITY;
            entries[slot][1] = -INFINITY;
            entries[slot][2] = -INFINITY;
            entries[slot][3] = -INFINITY;
        }
    }
    const float peak = block_reduce_float<true>(top, peak_partials);
    const float threshold = peak - refine_distance / scale;
    double total = 0.0;
    #pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
        const int group = threadIdx.x + slot * Threads;
        const bool valid = group < groups;
        const int column = group * 4;
        bool important[4];
        #pragma unroll
        for (int item = 0; item < 4; ++item) {
            important[item] = valid && entries[slot][item] >= threshold;
        }
        const int lane_count = static_cast<int>(important[0]) + static_cast<int>(important[1])
                             + static_cast<int>(important[2]) + static_cast<int>(important[3]);
        const unsigned any_important = __ballot_sync(0xffffffffu, lane_count != 0);
        if (any_important != 0u) {
            int prefix = lane_count;
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const int other = __shfl_up_sync(0xffffffffu, prefix, offset);
                if (lane >= offset) prefix += other;
            }
            const int warp_total = __shfl_sync(0xffffffffu, prefix, 31);
            int offset = 0;
            if (lane == 0) offset = atomicAdd(&found, warp_total);
            offset = __shfl_sync(0xffffffffu, offset, 0);
            int position = offset + prefix - lane_count;
            if (important[0]) indices[base + position++] = static_cast<unsigned short>(column);
            if (important[1]) indices[base + position++] = static_cast<unsigned short>(column + 1);
            if (important[2]) indices[base + position++] = static_cast<unsigned short>(column + 2);
            if (important[3]) {
                indices[base + position] = static_cast<unsigned short>(column + 3);
            }
        }
        float values[4];
        #pragma unroll
        for (int item = 0; item < 4; ++item) {
            values[item] = valid && !important[item]
                         ? __expf((entries[slot][item] - peak) * scale) : 0.0f;
        }
        total += static_cast<double>(values[0]) + static_cast<double>(values[1])
               + static_cast<double>(values[2]) + static_cast<double>(values[3]);
        if (valid) {
            const half h0 = __float2half_rn(values[0] * TailScale);
            const half h1 = __float2half_rn(values[1] * TailScale);
            const half h2 = __float2half_rn(values[2] * TailScale);
            const half h3 = __float2half_rn(values[3] * TailScale);
            const half2 low = __halves2half2(h0, h1);
            const half2 high = __halves2half2(h2, h3);
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned*>(&low);
            packed.y = *reinterpret_cast<const unsigned*>(&high);
            *reinterpret_cast<uint2*>(weights + base + column) = packed;
        }
    }
    const double sum = block_reduce<false>(total, partials);
    if (threadIdx.x == 0) {
        peaks[row] = peak;
        totals[row] = sum;
        lengths[row] = found;
    }
}

extern "C" int lf_partition(const float* scores, half* weights, unsigned short* indices, int* lengths,
                            double* totals, float* peaks, int count, float scale, float refine_distance,
                            cudaStream_t stream) {
    const bool vectorized = (count % 4 == 0)
        && ((reinterpret_cast<uintptr_t>(scores) & 15u) == 0u);
    if (vectorized) {
        if (count <= 8192) {
            partition_scores_vec<4, 512, 4><<<count, 512, 0, stream>>>(
                scores, weights, indices, lengths, totals, peaks, count, scale, refine_distance);
        } else if (count <= 10240) {
            partition_scores_vec<4, 640, 3><<<count, 640, 0, stream>>>(
                scores, weights, indices, lengths, totals, peaks, count, scale, refine_distance);
        } else if (count <= 12288) {
            partition_scores_vec<5, 640, 3><<<count, 640, 0, stream>>>(
                scores, weights, indices, lengths, totals, peaks, count, scale, refine_distance);
        } else {
            return cudaErrorInvalidValue;
        }
    } else if (count <= 8192) {
        partition_scores<16><<<count, 512, 0, stream>>>(
            scores, weights, indices, lengths, totals, peaks, count, scale, refine_distance);
    } else if (count <= 12288) {
        partition_scores<24><<<count, 512, 0, stream>>>(
            scores, weights, indices, lengths, totals, peaks, count, scale, refine_distance);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

constexpr int Warps = 4;

template <int Features>
__global__ void refine(const double* queries, const float* points, const unsigned short* indices, const int* lengths,
                       const double* totals, const float* peaks, const float* values, double* energy, int count, double scale) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int length = min(lengths[row], count);
    const float peak = peaks[row];
    constexpr int width = Features / 32;
    double query[width], result[width];
    #pragma unroll
    for (int item = 0; item < width; ++item) {
        query[item] = queries[row * Features + lane + item * 32];
        result[item] = 0.0;
    }
    double sum = 0.0;
    for (int offset = warp; offset < length; offset += Warps) {
        const int key = indices[row * count + offset];
        double elements[width];
        double dot = 0.0;
        #pragma unroll
        for (int item = 0; item < width; ++item) {
            elements[item] = static_cast<double>(points[key * Features + lane + item * 32]);
            dot = fma(query[item], elements[item], dot);
        }
        #pragma unroll
        for (int shift = 16; shift; shift >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu,dot,shift);
        }
        const double weight = static_cast<double>(
            __expf(static_cast<float>((dot - peak) * scale)));
        sum += weight;
        #pragma unroll
        for (int item = 0; item < width; ++item) {
            result[item] = fma(weight, elements[item], result[item]);
        }
    }
    __shared__ double partials[Warps][Features];
    __shared__ double sums[Warps];
    if (lane == 0) sums[warp] = sum;
    #pragma unroll
    for (int item = 0; item < width; ++item) {
        partials[warp][lane + item * 32] = result[item];
    }
    __syncthreads();
    if (warp == 0) {
        double denominator = totals[row];
        #pragma unroll
        for (int part = 0; part < Warps; ++part) denominator += sums[part];
        double squared = 0.0;
        #pragma unroll
        for (int item = 0; item < width; ++item) {
            const int feature = lane + 32 * item;
            double value = static_cast<double>(values[row * Features + feature]) / TailScale;
            #pragma unroll
            for (int part = 0; part < Warps; ++part) value += partials[part][feature];
            squared = fma(value, value, squared);
        }
        squared = warp_reduce<false>(squared);
        if (lane == 0) energy[row] = squared / (denominator * denominator);
    }
}

extern "C" int lf_refine(const double* queries, const float* points, const unsigned short* indices,
                         const int* lengths, const double* totals, const float* peaks, const float* values,
                         double* energy, int count, int features, double scale, cudaStream_t stream) {
    const int threads = 32 * Warps;
    switch (features) {
        case 64:
            refine<64><<<count, threads, 0, stream>>>(queries, points, indices, lengths, totals, peaks,
                                                    values, energy, count, scale);
            break;
        case 96:
            refine<96><<<count, threads, 0, stream>>>(queries, points, indices, lengths, totals, peaks,
                                                    values, energy, count, scale);
            break;
        case 128:
            refine<128><<<count, threads, 0, stream>>>(queries, points, indices, lengths, totals, peaks,
                                                    values, energy, count, scale);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

__device__ __forceinline__ double reduced_sine(double center) {
    if (fabs(center) > 0x1p48) return sin(center);
    const double periods = rint(center * 0.15915494309189535);
    const double angle = fma(-periods, 6.283185307179586, center);
    const double reduced = fma(-periods, 2.4492935982947064e-16, angle);
    return __sinf(static_cast<float>(reduced));
}

__device__ __forceinline__ double advance(double center, double neighbors, double dt) {
    const double laplacian = neighbors - 4.0 * center;
    const float value = static_cast<float>(center);
    if (fabsf(value) <= 2.0f) {
        const float square = value * value;
        float factor = fmaf(1.0058595069e-07f, square, -8.8258876604e-06f);
        factor = fmaf(factor, square, 0.00037496410994f);
        factor = fmaf(factor, square, -0.006870572981f);
        factor = fmaf(factor, square, 0.011685018745f);
        factor = fmaf(factor, square, -0.12337005452f);
        const float reaction = __fdividef(factor * value, square + 2.46740110027f);
        return center + dt * (0.2 * laplacian + reaction);
    }
    const float decay = __expf(-2.0f * fabsf(value));
    const double hyperbolic = copysignf(__fdividef(1.0f - decay, 1.0f + decay), value);
    const double sine = fabs(center) < 3.0 ? __sinf(value) : reduced_sine(center);
    return center + dt * (0.2 * laplacian - 0.1 * hyperbolic + 0.05 * sine);
}

__device__ __forceinline__ int periodic(int index, int size) {
    if (static_cast<unsigned>(index) < static_cast<unsigned>(size)) return index;
    const int remainder = index % size;
    return remainder < 0 ? remainder + size : remainder;
}

constexpr int Columns = 64;
constexpr int Rows = 40;
constexpr int BlockRows = 8;
constexpr int Depth = 4;
constexpr int TileRows = Rows - 2 * Depth;
constexpr int TileColumns = Columns - 2 * Depth;

__global__ void __launch_bounds__(Columns * BlockRows)
band_steps(const double* input, double* output, int height, int width, double dt, int across,
           int start_row, int valid_rows) {
    __shared__ double fields[2][Columns * Rows];
    constexpr int slots = Rows / BlockRows;
    const int first_row = (static_cast<int>(blockIdx.x) / across) * TileRows - Depth;
    const int first_column = (static_cast<int>(blockIdx.x) % across) * TileColumns - Depth;
    const int column = threadIdx.x;
    const int source_column = periodic(first_column + column, width);
    double centers[slots];
    #pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        const int row = threadIdx.y + BlockRows * slot;
        const int source_row = periodic(start_row + min(first_row + row, valid_rows + Depth - 1), height);
        centers[slot] = input[static_cast<long>(source_row) * width + source_column];
        fields[0][row * Columns + column] = centers[slot];
    }
    __syncthreads();
    #pragma unroll
    for (int step = 1; step <= Depth; ++step) {
        const double* source = fields[(step - 1) % 2];
        double* target = fields[step % 2];
        #pragma unroll
        for (int slot = 0; slot < slots; ++slot) {
            const int row = threadIdx.y + BlockRows * slot;
            if (column >= step && column < Columns - step && row >= step && row < Rows - step) {
                const int index = row * Columns + column;
                const double neighbors = source[index - Columns] + source[index + Columns]
                                       + source[index - 1] + source[index + 1];
                centers[slot] = advance(centers[slot], neighbors, dt);
                if (step != Depth) target[index] = centers[slot];
            }
        }
        if (step != Depth) __syncthreads();
    }
    #pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        const int row = threadIdx.y + BlockRows * slot;
        if (column >= Depth && column < Columns - Depth && row >= Depth && row < Rows - Depth
            && first_column + column < width && first_row + row < valid_rows) {
            output[static_cast<long>(periodic(first_row + row + start_row, height)) * width + first_column + column] =
                centers[slot];
        }
    }
}

__global__ void single_step(const double* input, double* output, long cells, int width, double dt) {
    const long index = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= cells) return;
    const int column = index % width;
    const long up = index < width ? index + cells - width : index - width;
    const long down = index + width >= cells ? index + width - cells : index + width;
    const long left = column == 0 ? index + width - 1 : index - 1;
    const long right = column == width - 1 ? index + 1 - width : index + 1;
    const double neighbors = input[up] + input[down] + input[left] + input[right];
    output[index] = advance(input[index], neighbors, dt);
}

static cudaError_t launch_tile(const double* input, double* output, int height, int width, double dt,
                               int start, int rows, cudaStream_t stream) {
    const int across = (width - 1) / TileColumns + 1;
    const int down = (rows - 1) / TileRows + 1;
    const dim3 block(Columns, BlockRows);
    band_steps<<<across * down, block, 0, stream>>>(input, output, height, width, dt, across, start, rows);
    return cudaGetLastError();
}

extern "C" int lf_stencil_multi(const double* input, double* output, int height, int width,
                                 double dt, int steps, cudaStream_t stream) {
    if (steps == Depth) {
        return launch_tile(input, output, height, width, dt, 0, height, stream);
    } else if (steps == 1) {
        const long cells = static_cast<long>(height) * width;
        single_step<<<(cells + 255) / 256, 256, 0, stream>>>(input, output, cells, width, dt);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

__global__ void deposit_band(double* grid, const double* energy, const long* coords, int count,
                             int width, int first, int last) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        const long row = coords[2 * index];
        if (row >= first && row < last) {
            atomicAdd(grid + row * width + coords[2 * index + 1], energy[index]);
        }
    }
}

extern "C" int lf_scatter_add(double* grid, const double* energy, const long* coords, int count,
                              int width, cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    deposit_band<<<(count + 127) / 128, 128, 0, stream>>>(grid, energy, coords, count, width, 0, INT_MAX);
    return cudaGetLastError();
}

class StreamEvent {
    cudaEvent_t event = nullptr;

public:
    cudaError_t create() {
        return cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    }

    cudaError_t handoff(cudaStream_t producer, cudaStream_t consumer) {
        const cudaError_t status = cudaEventRecord(event, producer);
        return status == cudaSuccess ? cudaStreamWaitEvent(consumer, event, 0) : status;
    }

    ~StreamEvent() {
        if (event) cudaEventDestroy(event);
    }
};

extern "C" int lf_band(const double* host, double* result, double* field, double* buffer, const double* energy,
                       const long* coords, int count, int height, int width, double dt, int steps, int bands,
                       cudaStream_t main, cudaStream_t upload, cudaStream_t download) {
    if (bands < 2 || steps < Depth || steps % Depth || height < 2 * steps) return cudaErrorInvalidValue;
    const int band_rows = ((height - 1) / (bands * TileRows) + 1) * TileRows;
    bands = (height + band_rows - 1) / band_rows;
    const int initial = height - band_rows * (bands - 1);
    StreamEvent ready, done;
    cudaError_t status = ready.create();
    if (status) return status;
    status = done.create();
    if (status) return status;
    for (int band = 0; band <= bands; ++band) {
        const bool seam = band == bands;
        const int first = band == 0 ? 0 : initial + (band - 1) * band_rows;
        const int last = initial + band * band_rows;
        if (!seam) {
            const long offset = static_cast<long>(first) * width;
            const size_t bytes = sizeof(double) * width * (last - first);
            status = cudaMemcpyAsync(field + offset, host + offset, bytes, cudaMemcpyHostToDevice, upload);
            if (status) return status;
            status = ready.handoff(upload, main);
            if (status) return status;
            if (count > 0) {
                deposit_band<<<(count + 127) / 128, 128, 0, main>>>(field, energy, coords, count, width, first, last);
                status = cudaGetLastError();
                if (status) return status;
            }
        }
        double* input = field;
        double* output = buffer;
        for (int step = Depth; step <= steps; step += Depth) {
            const int start = seam ? -step : std::max(step, first - step);
            const int rows = seam ? 2 * step : last - step - start;
            if (rows <= 0) break;
            status = launch_tile(input, output, height, width, dt, start, rows, main);
            if (status) return status;
            std::swap(input, output);
        }
        status = done.handoff(main, download);
        if (status) return status;
        if (seam) {
            const long offset = static_cast<long>(height - steps) * width;
            const size_t bytes = sizeof(double) * width * steps;
            status = cudaMemcpyAsync(result, input, bytes, cudaMemcpyDeviceToHost, download);
            if (status) return status;
            status = cudaMemcpyAsync(result + offset, input + offset, bytes, cudaMemcpyDeviceToHost, download);
        } else {
            const int row = std::max(steps, first - steps);
            if (row >= last - steps) continue;
            const long offset = static_cast<long>(row) * width;
            const size_t bytes = sizeof(double) * width * (last - steps - row);
            status = cudaMemcpyAsync(result + offset, input + offset, bytes, cudaMemcpyDeviceToHost, download);
        }
        if (status) return status;
    }
    return done.handoff(download, main);
}

__device__ __forceinline__ float reduced_sine_fast(float value) {
    if (fabsf(value) <= 1.0e4f) {
        const float periods = rintf(value * 0.15915494309189535f);
        float reduced = fmaf(-periods, 6.28125f, value);
        reduced = fmaf(-periods, 0.00193500518798828125f, reduced);
        reduced = fmaf(-periods, 3.019915982e-7f, reduced);
        return __sinf(reduced);
    }
    const double center = static_cast<double>(value);
    const double periods = rint(center * 0.15915494309189535);
    const double angle = fma(-periods, 6.283185307179586, center);
    const double reduced = fma(-periods, 2.4492935982947064e-16, angle);
    return __sinf(static_cast<float>(reduced));
}

__device__ __forceinline__ float advance_fast(float center, float neighbors, float dt) {
    const float laplacian = neighbors - 4.0f * center;
    const float magnitude = fabsf(center);
    if (magnitude <= 2.0f) {
        const float square = center * center;
        float factor = fmaf(1.0058595069e-07f, square, -8.8258876604e-06f);
        factor = fmaf(factor, square, 0.00037496410994f);
        factor = fmaf(factor, square, -0.006870572981f);
        factor = fmaf(factor, square, 0.011685018745f);
        factor = fmaf(factor, square, -0.12337005452f);
        const float reaction = __fdividef(factor * center, square + 2.46740110027f);
        return fmaf(dt, fmaf(0.2f, laplacian, reaction), center);
    }
    const float decay = __expf(-2.0f * magnitude);
    const float hyperbolic = copysignf(__fdividef(1.0f - decay, 1.0f + decay), center);
    const float sine = magnitude < 3.0f ? __sinf(center) : reduced_sine_fast(center);
    const float reaction = fmaf(-0.1f, hyperbolic, 0.05f * sine);
    return fmaf(dt, fmaf(0.2f, laplacian, reaction), center);
}

template <int DepthValue, int ColumnsValue, int RowsValue, int BlockRowsValue, int MinBlocks>
__global__ void __launch_bounds__(ColumnsValue * BlockRowsValue, MinBlocks)
band_steps_fast(const float* input, float* output, int height, int width, float dt, int across,
                int start_row, int valid_rows, int* flag) {
    const int stride = (width + 3) & ~3;
    constexpr int TileRowsValue = RowsValue - 2 * DepthValue;
    constexpr int TileColumnsValue = ColumnsValue - 2 * DepthValue;
    constexpr int Slots = RowsValue / BlockRowsValue;
    static_assert(RowsValue % BlockRowsValue == 0, "block rows must divide tile rows");
    static_assert(ColumnsValue % 32 == 0, "shared row stride must be warp aligned");
    __shared__ float fields[2][ColumnsValue * RowsValue];
    const int first_row = (static_cast<int>(blockIdx.x) / across) * TileRowsValue - DepthValue;
    const int first_column = (static_cast<int>(blockIdx.x) % across) * TileColumnsValue - DepthValue;
    const int column = threadIdx.x;
    const int source_column = periodic(first_column + column, width);
    float centers[Slots];
    #pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
        const int row = threadIdx.y + BlockRowsValue * slot;
        const int source_row =
            periodic(start_row + min(first_row + row, valid_rows + DepthValue - 1), height);
        centers[slot] = static_cast<float>(input[static_cast<long>(source_row) * stride + source_column]);
        if (!isfinite(centers[slot])) {
            atomicMax(flag, 1000000000);
        } else if (fabsf(centers[slot]) > 24.0f) {
            atomicAdd(flag, 1);
        }
        fields[0][row * ColumnsValue + column] = centers[slot];
    }
    __syncthreads();
    for (int step = 1; step <= DepthValue; ++step) {
        const float* source = fields[(step - 1) & 1];
        float* target = fields[step & 1];
        #pragma unroll
        for (int slot = 0; slot < Slots; ++slot) {
            const int row = threadIdx.y + BlockRowsValue * slot;
            if (column >= step && column < ColumnsValue - step && row >= step
                && row < RowsValue - step) {
                const int index = row * ColumnsValue + column;
                const float neighbors =
                    source[index - ColumnsValue] + source[index + ColumnsValue]
                    + source[index - 1] + source[index + 1];
                centers[slot] = advance_fast(centers[slot], neighbors, dt);
                if (step != DepthValue) target[index] = centers[slot];
            }
        }
        if (step != DepthValue) __syncthreads();
    }
    #pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
        const int row = threadIdx.y + BlockRowsValue * slot;
        if (column >= DepthValue && column < ColumnsValue - DepthValue && row >= DepthValue
            && row < RowsValue - DepthValue && first_column + column < width
            && first_row + row < valid_rows) {
            output[static_cast<long>(periodic(first_row + row + start_row, height)) * stride
                   + first_column + column] = centers[slot];
            if (!isfinite(centers[slot])) {
                atomicMax(flag, 1000000000);
            } else if (fabsf(centers[slot]) > 24.0f) {
                atomicAdd(flag, 1);
            }
        }
    }
}

__device__ __forceinline__ float advance_slow(float center, float neighbors, float dt) {
    const float laplacian = neighbors - 4.0f * center;
    const float magnitude = fabsf(center);
    const float decay = __expf(-2.0f * magnitude);
    const float hyperbolic = copysignf(__fdividef(1.0f - decay, 1.0f + decay), center);
    const float sine = magnitude < 3.0f ? __sinf(center) : reduced_sine_fast(center);
    const float reaction = fmaf(-0.1f, hyperbolic, 0.05f * sine);
    return fmaf(dt, fmaf(0.2f, laplacian, reaction), center);
}

__device__ __forceinline__ int wrap_once(int index, int size) {
    if (index < 0) return index + size;
    if (index >= size) return index - size;
    return index;
}

template <int Degree>
__device__ __forceinline__ float reaction_degree(float center) {
    const float square = center * center;
    if (Degree == 19) {
        float factor = fmaf(9.315709413757397e-08f, square, -2.1420388672873085e-06f);
        factor = fmaf(factor, square, 2.206000869182702e-05f);
        factor = fmaf(factor, square, -0.00013651619798371354f);
        factor = fmaf(factor, square, 0.0005821158120483888f);
        factor = fmaf(factor, square, -0.001896693171166202f);
        factor = fmaf(factor, square, 0.005209589059856085f);
        factor = fmaf(factor, square, -0.01285478164400784f);
        factor = fmaf(factor, square, 0.024989875921173337f);
        factor = fmaf(factor, square, -0.04999950678049555f);
        return factor * center;
    } else if (Degree == 17) {
        float factor = fmaf(-3.9419524711722524e-07f, square, 8.275469596712095e-06f);
        factor = fmaf(factor, square, -7.71863586126692e-05f);
        factor = fmaf(factor, square, 0.00043074705442445115f);
        factor = fmaf(factor, square, -0.0016640367060252324f);
        factor = fmaf(factor, square, 0.0050004057408761255f);
        factor = fmaf(factor, square, -0.012753463893170577f);
        factor = fmaf(factor, square, 0.024967734957883705f);
        factor = fmaf(factor, square, -0.04999810196915209f);
        return factor * center;
    } else if (Degree == 4) {
        float factor = fmaf(-7.7371227143280728e-06f, square, 0.00037071164219637065f);
        factor = fmaf(factor, square, -0.0068634235941243248f);
        factor = fmaf(factor, square, 0.011680331566007505f);
        factor = fmaf(factor, square, -0.12336937445835726f);
        return __fdividef(factor * center, square + 2.46740110027f);
    } else if (Degree == 44) {
        constexpr float c0 = -0.12336937445835726f - 0.8f * 2.46740110027f;
        float factor = fmaf(-7.7371227143280728e-06f, square, 0.00037071164219637065f);
        factor = fmaf(factor, square, -0.0068634235941243248f);
        factor = fmaf(factor, square, 0.011680331566007505f - 0.8f);
        factor = fmaf(factor, square, c0);
        return __fdividef(factor * center, square + 2.46740110027f);
    } else {
        float factor = fmaf(1.0058595069e-07f, square, -8.8258876604e-06f);
        factor = fmaf(factor, square, 0.00037496410994f);
        factor = fmaf(factor, square, -0.006870572981f);
        factor = fmaf(factor, square, 0.011685018745f);
        factor = fmaf(factor, square, -0.12337005452f);
        return __fdividef(factor * center, square + 2.46740110027f);
    }
}

template <int Degree>
__device__ __forceinline__ float advance_degree(float center, float neighbors, float dt) {
    if (Degree == 44) {
        const float reaction = reaction_degree<Degree>(center);
        return fmaf(dt, fmaf(0.2f, neighbors, reaction), center);
    }
    const float laplacian = fmaf(-4.0f, center, neighbors);
    const float reaction = reaction_degree<Degree>(center);
    return fmaf(dt, fmaf(0.2f, laplacian, reaction), center);
}

template <int Degree, int RowSlots, int RowsValue, int Mode>
__device__ __forceinline__ void tile_step(float4 (&fields)[2][RowsValue][32], int lane,
                                          int row_base, int step,
                                          float (&centers)[RowSlots][4], float dt,
                                          bool store_shared) {
    const int source_parity = (step - 1) & 1;
    const int target_parity = step & 1;
    const int top_row = row_base > 0 ? row_base - 1 : 0;
    const int bottom_row =
        row_base + RowSlots < RowsValue ? row_base + RowSlots : RowsValue - 1;
    const float4 top4 = fields[source_parity][top_row][lane];
    const float4 bottom4 = fields[source_parity][bottom_row][lane];
    const float top_values[4] = {top4.x, top4.y, top4.z, top4.w};
    const float bottom_values[4] = {bottom4.x, bottom4.y, bottom4.z, bottom4.w};
    float edge_left[RowSlots];
    float edge_right[RowSlots];
    float prev_left[RowSlots];
    #pragma unroll
    for (int slot = 0; slot < RowSlots; ++slot) {
        edge_left[slot] = __shfl_up_sync(0xffffffffu, centers[slot][3], 1);
        edge_right[slot] = __shfl_down_sync(0xffffffffu, centers[slot][0], 1);
        prev_left[slot] = edge_left[slot];
    }
    #pragma unroll
    for (int column = 0; column < 4; ++column) {
        float old_column[RowSlots];
        #pragma unroll
        for (int slot = 0; slot < RowSlots; ++slot) {
            old_column[slot] = centers[slot][column];
        }
        #pragma unroll
        for (int slot = 0; slot < RowSlots; ++slot) {
            const float up = slot > 0 ? old_column[slot - 1] : top_values[column];
            const float down =
                slot + 1 < RowSlots ? old_column[slot + 1] : bottom_values[column];
            const float right = column < 3 ? centers[slot][column + 1] : edge_right[slot];
            const float neighbors = up + down + prev_left[slot] + right;
            const float center = old_column[slot];
            if (Mode == 0) {
                centers[slot][column] = advance_degree<Degree>(center, neighbors, dt);
            } else {
                centers[slot][column] =
                    fabsf(center) <= 2.0f
                        ? advance_degree<Degree>(center, neighbors, dt)
                        : advance_slow(center, neighbors, dt);
            }
        }
        #pragma unroll
        for (int slot = 0; slot < RowSlots; ++slot) {
            prev_left[slot] = old_column[slot];
        }
    }
    if (store_shared) {
        #pragma unroll
        for (int slot = 0; slot < RowSlots; ++slot) {
            fields[target_parity][row_base + slot][lane] =
                make_float4(centers[slot][0], centers[slot][1], centers[slot][2],
                            centers[slot][3]);
        }
    }
}

template <int DepthValue, int RowsValue, int RowSlots, int MinBlocks, int Degree = 5,
          bool SkipRows = true, bool FastOnly = false>
__global__ void __launch_bounds__(32 * (RowsValue / RowSlots), MinBlocks)
band_steps_vec2(const float* __restrict__ input, float* __restrict__ output, int height,
                int width, float dt, int start_row, int valid_rows, int* flag) {
    const int stride = (width + 3) & ~3;
    constexpr int TileRowsValue = RowsValue - 2 * DepthValue;
    constexpr int HaloColumns = (DepthValue + 3) & ~3;
    constexpr int TileColumnsValue = 128 - 2 * HaloColumns;
    static_assert(RowsValue % RowSlots == 0, "row slots must divide tile rows");
    __shared__ __align__(16) float4 fields[2][RowsValue][32];
    const int lane = threadIdx.x;
    const int thread_row = threadIdx.y;
    const int row_base = thread_row * RowSlots;
    const int first_row = static_cast<int>(blockIdx.y) * TileRowsValue - DepthValue;
    const int first_column = static_cast<int>(blockIdx.x) * TileColumnsValue - HaloColumns;
    const int local_column = lane * 4;
    const int base_column = first_column + local_column;
    const bool width_vec4 = (stride & 3) == 0;
    const bool vec_load = width_vec4 && base_column >= 0 && base_column + 3 < width;
    float centers[RowSlots][4];
    unsigned int load_max_bits = 0;
    #pragma unroll
    for (int slot = 0; slot < RowSlots; ++slot) {
        const int row = row_base + slot;
        const int source_row =
            wrap_once(start_row + min(first_row + row, valid_rows + DepthValue - 1), height);
        const float* source = input + static_cast<long>(source_row) * stride;
        float4 values;
        if (vec_load) {
            values = *reinterpret_cast<const float4*>(source + base_column);
        } else {
            int columns[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                columns[j] = wrap_once(first_column + local_column + j, width);
            }
            values.x = source[columns[0]];
            values.y = source[columns[1]];
            values.z = source[columns[2]];
            values.w = source[columns[3]];
        }
        centers[slot][0] = values.x;
        centers[slot][1] = values.y;
        centers[slot][2] = values.z;
        centers[slot][3] = values.w;
        fields[0][row][lane] = values;
        const unsigned int b0 = __float_as_uint(values.x) & 0x7fffffffu;
        const unsigned int b1 = __float_as_uint(values.y) & 0x7fffffffu;
        const unsigned int b2 = __float_as_uint(values.z) & 0x7fffffffu;
        const unsigned int b3 = __float_as_uint(values.w) & 0x7fffffffu;
        load_max_bits = max(load_max_bits, max(max(b0, b1), max(b2, b3)));
    }
    if (load_max_bits > 0x41c00000u) {
        if (load_max_bits >= 0x7f800000u) atomicMax(flag, 1000000000);
        else atomicAdd(flag, 1);
    }
    const bool tile_slow =
        FastOnly ? false : (__syncthreads_or(load_max_bits > 0x40000000u) != 0);
    if (FastOnly) __syncthreads();
    if (!tile_slow) {
        #pragma unroll
        for (int step = 1; step <= DepthValue; ++step) {
            const bool active_rows =
                !SkipRows || !(row_base + RowSlots <= step || row_base >= RowsValue - step);
            if (active_rows) {
                tile_step<Degree, RowSlots, RowsValue, 0>(
                    fields, lane, row_base, step, centers, dt, step != DepthValue);
            }
            if (step != DepthValue) __syncthreads();
        }
    } else {
        for (int step = 1; step <= DepthValue; ++step) {
            const bool active_rows =
                !SkipRows || !(row_base + RowSlots <= step || row_base >= RowsValue - step);
            if (active_rows) {
                tile_step<Degree, RowSlots, RowsValue, 1>(
                    fields, lane, row_base, step, centers, dt, step != DepthValue);
            }
            if (step != DepthValue) __syncthreads();
        }
    }
    unsigned int store_max_bits = 0;
    const bool lane_output = local_column >= HaloColumns && local_column + 3 < 128 - HaloColumns;
    if (!lane_output) return;
    const bool vec_store = width_vec4 && base_column + 3 < width;
    #pragma unroll
    for (int slot = 0; slot < RowSlots; ++slot) {
        const int row = row_base + slot;
        if (row >= DepthValue && row < RowsValue - DepthValue && first_row + row < valid_rows) {
            const int output_row = wrap_once(first_row + row + start_row, height);
            float* destination = output + static_cast<long>(output_row) * stride;
            if (vec_store) {
                const float4 values = make_float4(
                    centers[slot][0], centers[slot][1], centers[slot][2], centers[slot][3]);
                *reinterpret_cast<float4*>(destination + base_column) = values;
                const unsigned int b0 = __float_as_uint(values.x) & 0x7fffffffu;
                const unsigned int b1 = __float_as_uint(values.y) & 0x7fffffffu;
                const unsigned int b2 = __float_as_uint(values.z) & 0x7fffffffu;
                const unsigned int b3 = __float_as_uint(values.w) & 0x7fffffffu;
                const unsigned int highest = max(max(b0, b1), max(b2, b3));
                store_max_bits = max(store_max_bits, highest);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int column = local_column + j;
                    const int global_column = first_column + column;
                    if (global_column < width) {
                        const float value = centers[slot][j];
                        destination[global_column] = value;
                        const unsigned int bits = __float_as_uint(value) & 0x7fffffffu;
                        store_max_bits = max(store_max_bits, bits);
                    }
                }
            }
        }
    }
    if (store_max_bits > 0x41c00000u) {
        if (store_max_bits >= 0x7f800000u) atomicMax(flag, 1000000000);
        else atomicAdd(flag, 1);
    }
}

__global__ void convert_band_to_float(const double* input, float* output, long cells) {
    const long index = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < cells) output[index] = static_cast<float>(input[index]);
}

__global__ void convert_band_to_double(const float* input, double* output, long cells) {
    const long index = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < cells) output[index] = static_cast<double>(input[index]);
}

__global__ void convert_band_to_float_padded(const double* input, float* output, int rows,
                                             int width, int stride) {
    const long cells = static_cast<long>(rows) * width;
    const long index = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < cells) {
        const int row = static_cast<int>(index / width);
        const int column = static_cast<int>(index - static_cast<long>(row) * width);
        output[static_cast<long>(row) * stride + column] = static_cast<float>(input[index]);
    }
}

__global__ void convert_band_to_double_padded(const float* input, double* output, int rows,
                                              int width, int stride) {
    const long cells = static_cast<long>(rows) * width;
    const long index = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < cells) {
        const int row = static_cast<int>(index / width);
        const int column = static_cast<int>(index - static_cast<long>(row) * width);
        output[index] = static_cast<double>(input[static_cast<long>(row) * stride + column]);
    }
}

__global__ void deposit_band_float(float* grid, const double* energy, const long* coords, int count,
                                   int stride, int first, int last) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    long pos = -1;
    float val = 0.0f;
    if (index < count) {
        const long row = coords[2 * index];
        if (row >= first && row < last) {
            pos = row * stride + coords[2 * index + 1];
            val = static_cast<float>(energy[index]);
        }
    }
    unsigned active = __ballot_sync(0xffffffffu, pos >= 0);
    if (!active || pos < 0) return;
    unsigned match = __match_any_sync(active, pos);
    int lane = threadIdx.x & 31;
    int leader = __ffs(match) - 1;
    float sum = 0.0f;
    unsigned rem = match;
    while (rem) {
        int src_lane = __ffs(rem) - 1;
        sum += __shfl_sync(match, val, src_lane);
        rem &= rem - 1;
    }
    if (lane == leader) atomicAdd(grid + pos, sum);
}

template <int DepthValue, int ColumnsValue, int RowsValue, int BlockRowsValue, int MinBlocks>
static cudaError_t launch_fast_tile(const float* input, float* output, int height, int width,
                                    float dt, int start, int rows, int* flag, cudaStream_t stream) {
    constexpr int TileRowsValue = RowsValue - 2 * DepthValue;
    constexpr int TileColumnsValue = ColumnsValue - 2 * DepthValue;
    const int across = (width - 1) / TileColumnsValue + 1;
    const int down = (rows - 1) / TileRowsValue + 1;
    const dim3 block(ColumnsValue, BlockRowsValue);
    band_steps_fast<DepthValue, ColumnsValue, RowsValue, BlockRowsValue, MinBlocks>
        <<<across * down, block, 0, stream>>>(input, output, height, width, dt, across, start, rows,
                                              flag);
    return cudaGetLastError();
}

template <int DepthValue, int RowsValue, int RowSlots, int MinBlocks, int Degree = 5,
          bool SkipRows = true, bool FastOnly = false>
static cudaError_t launch_fast_vec2(const float* input, float* output, int height, int width,
                                    float dt, int start, int rows, int* flag,
                                    cudaStream_t stream) {
    constexpr int TileRowsValue = RowsValue - 2 * DepthValue;
    constexpr int HaloColumns = (DepthValue + 3) & ~3;
    constexpr int TileColumnsValue = 128 - 2 * HaloColumns;
    const int across = (width - 1) / TileColumnsValue + 1;
    const int down = (rows - 1) / TileRowsValue + 1;
    const dim3 block(32, RowsValue / RowSlots);
    const dim3 grid(across, down);
    band_steps_vec2<DepthValue, RowsValue, RowSlots, MinBlocks, Degree, SkipRows, FastOnly>
        <<<grid, block, 0, stream>>>(input, output, height, width, dt, start, rows, flag);
    return cudaGetLastError();
}

static cudaError_t launch_fast_variant(const float* input, float* output, int height, int width,
                                       float dt, int start, int rows, int variant, int* flag,
                                       cudaStream_t stream) {
    switch (variant) {
        case 0:
            return launch_fast_tile<8, 96, 60, 10, 2>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 1:
            return launch_fast_tile<8, 96, 64, 8, 2>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 2:
            return launch_fast_tile<4, 96, 60, 10, 2>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 3:
            return launch_fast_tile<16, 96, 64, 8, 2>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 4:
            return launch_fast_tile<8, 64, 80, 16, 2>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 5:
            return launch_fast_tile<8, 64, 64, 16, 2>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 6:
            return launch_fast_tile<8, 64, 96, 16, 2>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 21:
            return launch_fast_vec2<8, 48, 2, 2, 5>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 32:
            return launch_fast_vec2<8, 48, 2, 2, 4>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 37:
            return launch_fast_vec2<8, 48, 2, 2, 44>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 38:
            return launch_fast_vec2<5, 48, 2, 2, 5>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 39:
            return launch_fast_vec2<4, 48, 2, 2, 5>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 40:
            return launch_fast_vec2<5, 48, 2, 2, 4>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 41:
            return launch_fast_vec2<4, 48, 2, 2, 4>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 44:
            return launch_fast_vec2<5, 48, 2, 2, 44>(
                input, output, height, width, dt, start, rows, flag, stream);
        case 45:
            return launch_fast_vec2<4, 48, 2, 2, 44>(
                input, output, height, width, dt, start, rows, flag, stream);
        default:
            return cudaErrorInvalidValue;
    }
}

static void fast_plan(int variant, int& depth, int& tile_rows) {
    switch (variant) {
        case 0:
            depth = 8;
            tile_rows = 44;
            break;
        case 1:
            depth = 8;
            tile_rows = 48;
            break;
        case 2:
            depth = 4;
            tile_rows = 52;
            break;
        case 3:
            depth = 16;
            tile_rows = 32;
            break;
        case 4:
            depth = 8;
            tile_rows = 64;
            break;
        case 5:
            depth = 8;
            tile_rows = 48;
            break;
        case 6:
            depth = 8;
            tile_rows = 80;
            break;
        case 21:
            depth = 8;
            tile_rows = 32;
            break;
        case 32:
        case 37:
            depth = 8;
            tile_rows = 32;
            break;
        case 38:
        case 40:
        case 44:
            depth = 5;
            tile_rows = 38;
            break;
        case 39:
        case 41:
        case 45:
            depth = 4;
            tile_rows = 40;
            break;
        default:
            depth = 0;
            tile_rows = 0;
            break;
    }
}

static void configure_fast_variant(int variant) {
    static bool configured[64] = {};
    if (variant < 0 || variant >= 64 || configured[variant]) return;
    switch (variant) {
        case 0:
            cudaFuncSetAttribute(band_steps_fast<8, 96, 60, 10, 2>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 1:
            cudaFuncSetAttribute(band_steps_fast<8, 96, 64, 8, 2>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 2:
            cudaFuncSetAttribute(band_steps_fast<4, 96, 60, 10, 2>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 3:
            cudaFuncSetAttribute(band_steps_fast<16, 96, 64, 8, 2>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 4:
            cudaFuncSetAttribute(band_steps_fast<8, 64, 80, 16, 2>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 5:
            cudaFuncSetAttribute(band_steps_fast<8, 64, 64, 16, 2>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 6:
            cudaFuncSetAttribute(band_steps_fast<8, 64, 96, 16, 2>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 21:
            cudaFuncSetAttribute(band_steps_vec2<8, 48, 2, 2, 5, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 32:
            cudaFuncSetAttribute(band_steps_vec2<8, 48, 2, 2, 4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 37:
            cudaFuncSetAttribute(band_steps_vec2<8, 48, 2, 2, 44, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 38:
            cudaFuncSetAttribute(band_steps_vec2<5, 48, 2, 2, 5, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 39:
            cudaFuncSetAttribute(band_steps_vec2<4, 48, 2, 2, 5, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 40:
            cudaFuncSetAttribute(band_steps_vec2<5, 48, 2, 2, 4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 41:
            cudaFuncSetAttribute(band_steps_vec2<4, 48, 2, 2, 4, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 44:
            cudaFuncSetAttribute(band_steps_vec2<5, 48, 2, 2, 44, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
        case 45:
            cudaFuncSetAttribute(band_steps_vec2<4, 48, 2, 2, 44, true, false>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
            break;
    }
    cudaGetLastError();
    configured[variant] = true;
}

struct BandGraphKey {
    const float* field32;
    float* buffer32;
    int* flag;
    int height;
    int width;
    int steps;
    int variant;
    int seam;
    int first;
    int last;
    unsigned int dt_bits;

    bool operator==(const BandGraphKey& other) const {
        return field32 == other.field32 && buffer32 == other.buffer32 && flag == other.flag
            && height == other.height && width == other.width && steps == other.steps
            && variant == other.variant && seam == other.seam && first == other.first
            && last == other.last && dt_bits == other.dt_bits;
    }
};

struct BandGraphEntry {
    BandGraphKey key;
    cudaGraphExec_t exec;
};

static std::vector<BandGraphEntry>& band_graph_entries() {
    static std::vector<BandGraphEntry> entries;
    return entries;
}

static int band_graph_launches(int depth, int steps, bool seam, int first, int last) {
    int launches = 0;
    for (int step = depth; step <= steps; step += depth) {
        const int start = seam ? -step : std::max(step, first - step);
        const int rows = seam ? 2 * step : last - step - start;
        if (rows <= 0) break;
        ++launches;
    }
    return launches;
}

static cudaError_t capture_band_graph(const BandGraphKey& key, int depth, float dt,
                                      cudaGraphExec_t* out) {
    cudaStream_t capture = nullptr;
    cudaError_t status = cudaStreamCreateWithFlags(&capture, cudaStreamNonBlocking);
    if (status) return status;
    status = cudaStreamBeginCapture(capture, cudaStreamCaptureModeThreadLocal);
    if (status) {
        cudaStreamDestroy(capture);
        return status;
    }
    float* input = const_cast<float*>(key.field32);
    float* output = key.buffer32;
    status = cudaSuccess;
    for (int step = depth; step <= key.steps; step += depth) {
        const bool seam = key.seam != 0;
        const int start = seam ? -step : std::max(step, key.first - step);
        const int rows = seam ? 2 * step : key.last - step - start;
        if (rows <= 0) break;
        status = launch_fast_variant(input, output, key.height, key.width, dt, start, rows,
                                     key.variant, key.flag, capture);
        if (status) break;
        std::swap(input, output);
    }
    cudaGraph_t graph = nullptr;
    if (status == cudaSuccess) {
        status = cudaStreamEndCapture(capture, &graph);
    } else {
        cudaGraph_t discard = nullptr;
        if (cudaStreamEndCapture(capture, &discard) == cudaSuccess && discard) {
            cudaGraphDestroy(discard);
        }
    }
    cudaStreamDestroy(capture);
    if (status) {
        if (graph) cudaGraphDestroy(graph);
        return status;
    }
    status = cudaGraphInstantiate(out, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    return status;
}

static cudaError_t get_band_graph(const BandGraphKey& key, int depth, float dt,
                                  cudaGraphExec_t* out) {
    auto& entries = band_graph_entries();
    for (const auto& entry : entries) {
        if (entry.key == key) {
            *out = entry.exec;
            return cudaSuccess;
        }
    }
    cudaGraphExec_t exec = nullptr;
    cudaError_t status = capture_band_graph(key, depth, dt, &exec);
    if (status) return status;
    if (entries.size() >= 128) {
        cudaGraphExecDestroy(entries.front().exec);
        entries.erase(entries.begin());
    }
    entries.push_back(BandGraphEntry{key, exec});
    *out = exec;
    return cudaSuccess;
}

static bool band_graphs_supported = true;

struct PrecastJob {
    const double* host;
    float* stage;
    int width;
    int stride;
    int bands;
    int band_rows;
    int initial;
    std::mutex mutex;
    std::condition_variable cv;
    int produced = 0;
    bool abort = false;
    std::thread worker;

    void start() {
        worker = std::thread([this]() { run(); });
    }

    void run() {
        for (int band = 0; band < bands; ++band) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (abort) return;
            }
            const int first = band == 0 ? 0 : initial + (band - 1) * band_rows;
            const int last = initial + band * band_rows;
            const long input_offset = static_cast<long>(first) * width;
            const long output_offset = static_cast<long>(first) * stride;
            convert_double_to_float_padded_host(
                host + input_offset, stage + output_offset, last - first, width, stride);
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (abort) return;
                produced = band + 1;
                cv.notify_all();
            }
        }
    }

    cudaError_t wait_band(int band) {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [this, band]() { return abort || produced > band; });
        return produced > band ? cudaSuccess : cudaErrorUnknown;
    }

    void cancel() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            abort = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    ~PrecastJob() { cancel(); }
};

extern "C" void* lf_precast_start(const double* host, float* stage, int height, int width,
                                  int steps, int bands, int variant) {
    int depth = 0;
    int tile_rows = 0;
    fast_plan(variant, depth, tile_rows);
    if (depth == 0 || tile_rows <= 0 || steps < depth || steps % depth || height < 2 * steps
            || bands < 2 || host == nullptr || stage == nullptr) {
        return nullptr;
    }
    const int band_rows = ((height - 1) / (bands * tile_rows) + 1) * tile_rows;
    const int resolved_bands = (height + band_rows - 1) / band_rows;
    if (resolved_bands < 2) return nullptr;
    const int initial = height - band_rows * (resolved_bands - 1);
    PrecastJob* job = new PrecastJob;
    job->host = host;
    job->stage = stage;
    job->width = width;
    job->stride = (width + 3) & ~3;
    job->bands = resolved_bands;
    job->band_rows = band_rows;
    job->initial = initial;
    job->start();
    return job;
}

extern "C" void lf_precast_cancel(void* raw) {
    if (raw == nullptr) return;
    PrecastJob* job = static_cast<PrecastJob*>(raw);
    job->cancel();
    delete job;
}

static inline void cast_normal_rows_l3(const double* in, float* out, int rows, int width,
                                       int stride, int threads) {
    if (stride == width) {
        long cells = static_cast<long>(rows) * width;
        if (threads <= 1) {
            #pragma GCC ivdep
            for (long i = 0; i < cells; ++i) out[i] = static_cast<float>(in[i]);
        } else {
            #pragma omp parallel for simd num_threads(threads) schedule(static)
            for (long i = 0; i < cells; ++i) out[i] = static_cast<float>(in[i]);
        }
    } else {
        if (threads <= 1) {
            for (int r = 0; r < rows; ++r) {
                const double* src = in + static_cast<long>(r) * width;
                float* dst = out + static_cast<long>(r) * stride;
                #pragma GCC ivdep
                for (int c = 0; c < width; ++c) dst[c] = static_cast<float>(src[c]);
            }
        } else {
            #pragma omp parallel for num_threads(threads) schedule(static)
            for (int r = 0; r < rows; ++r) {
                const double* src = in + static_cast<long>(r) * width;
                float* dst = out + static_cast<long>(r) * stride;
                #pragma omp simd
                for (int c = 0; c < width; ++c) dst[c] = static_cast<float>(src[c]);
            }
        }
    }
}

static cudaEvent_t g_small_ready = nullptr;
static cudaEvent_t g_small_done = nullptr;

extern "C" int lf_preupload_small(const double* host, float* stage, float* field32,
                                  int height, int width, cudaStream_t upload) {
    if (!g_small_ready) {
        cudaError_t st = cudaEventCreateWithFlags(&g_small_ready, cudaEventDisableTiming);
        if (st) return st;
    }
    const int stride = (width + 3) & ~3;
    cast_normal_rows_l3(host, stage, height, width, stride, 2);
    cudaError_t st = cudaMemcpyAsync(field32, stage, sizeof(float) * stride * height,
                                     cudaMemcpyHostToDevice, upload);
    if (st) return st;
    return cudaEventRecord(g_small_ready, upload);
}

extern "C" int lf_small_grid_fast(const double* host, double* result, double* field64,
                                  float* field32, float* buffer32, int* flag, float* stage,
                                  const double* energy, const long* coords, int count,
                                  int height, int width, double dt, int steps, int variant,
                                  int preuploaded, cudaStream_t main, cudaStream_t upload,
                                  cudaStream_t download) {
    int depth = 0, tile_rows = 0;
    fast_plan(variant, depth, tile_rows);
    if (depth == 0 || steps <= 0 || steps % depth) return cudaErrorInvalidValue;
    configure_fast_variant(variant);
    const int stride = (width + 3) & ~3;
    const long cells = static_cast<long>(height) * width;
    const float dt32 = static_cast<float>(dt);
    if (!g_small_ready) {
        cudaError_t st = cudaEventCreateWithFlags(&g_small_ready, cudaEventDisableTiming);
        if (st) return st;
    }
    if (!g_small_done) {
        cudaError_t st = cudaEventCreateWithFlags(&g_small_done, cudaEventDisableTiming);
        if (st) return st;
    }
    cudaError_t st = cudaSuccess;
    if (!preuploaded) {
        cast_normal_rows_l3(host, stage, height, width, stride, 2);
        st = cudaMemcpyAsync(field32, stage, sizeof(float) * stride * height,
                             cudaMemcpyHostToDevice, upload);
        if (st) return st;
        st = cudaEventRecord(g_small_ready, upload);
        if (st) return st;
    }
    st = cudaStreamWaitEvent(main, g_small_ready, 0);
    if (st) return st;
    st = cudaMemsetAsync(flag, 0, sizeof(int), main);
    if (st) return st;
    if (count > 0) {
        deposit_band_float<<<(count + 127) / 128, 128, 0, main>>>(
            field32, energy, coords, count, stride, 0, INT_MAX);
        st = cudaGetLastError();
        if (st) return st;
    }
    float* input = field32;
    float* output = buffer32;
    for (int step = depth; step <= steps; step += depth) {
        st = launch_fast_variant(input, output, height, width, dt32, 0, height, variant, flag, main);
        if (st) return st;
        std::swap(input, output);
    }
    convert_band_to_double_padded<<<(cells + 255) / 256, 256, 0, main>>>(
        input, field64, height, width, stride);
    st = cudaGetLastError();
    if (st) return st;
    st = cudaEventRecord(g_small_done, main);
    if (st) return st;
    st = cudaStreamWaitEvent(download, g_small_done, 0);
    if (st) return st;
    st = cudaMemcpyAsync(result, field64, sizeof(double) * cells, cudaMemcpyDeviceToHost, download);
    if (st) return st;
    st = cudaEventRecord(g_small_done, download);
    if (st) return st;
    return cudaStreamWaitEvent(main, g_small_done, 0);
}

extern "C" int lf_band_fast(const double* host, double* result, double* field64, float* field32,
                            float* buffer32, int* flag, float* stage0, float* stage1,
                            float* stage_out0, float* stage_out1, const double* energy,
                            const long* coords, int count, int height, int width, double dt,
                            int steps, int bands, int variant, int pin, cudaStream_t main,
                            cudaStream_t upload, cudaStream_t download, int graph_mode,
                            void* precast_raw) {
    int depth = 0;
    int tile_rows = 0;
    fast_plan(variant, depth, tile_rows);
    if (depth == 0 || bands < 2 || steps < depth || steps % depth || height < 2 * steps) {
        return cudaErrorInvalidValue;
    }
    configure_fast_variant(variant);
    const float dt32 = static_cast<float>(dt);
    const int stride = (width + 3) & ~3;
    if (!band_graphs_supported) graph_mode = 0;
    const int band_rows = ((height - 1) / (bands * tile_rows) + 1) * tile_rows;
    bands = (height + band_rows - 1) / band_rows;
    const int initial = height - band_rows * (bands - 1);
    PrecastJob* precast = static_cast<PrecastJob*>(precast_raw);
    const bool use_precast = pin >= 2 && precast != nullptr && stage0 != nullptr;
    bool registered = false;
    if (pin == 1) {
        const cudaError_t registration =
            cudaHostRegister(const_cast<double*>(host), sizeof(double) * height * width, cudaHostRegisterDefault);
        if (registration == cudaSuccess) {
            registered = true;
        } else if (registration != cudaErrorHostMemoryAlreadyRegistered) {
            cudaGetLastError();
        }
    }
    cudaEvent_t uploaded[2] = {nullptr, nullptr};
    cudaEvent_t downloaded[4] = {nullptr, nullptr, nullptr, nullptr};
    bool stage_used[2] = {false, false};
    bool pending_output[4] = {false, false, false, false};
    double* pending_result[4] = {nullptr, nullptr, nullptr, nullptr};
    long pending_cells[4] = {0, 0, 0, 0};
    int pending_rows[4] = {0, 0, 0, 0};
    const long out_stride = stage_out1 - stage_out0;
    if (pin >= 2 && !use_precast) {
        for (int slot = 0; slot < 2; ++slot) {
            cudaError_t created = cudaEventCreateWithFlags(&uploaded[slot], cudaEventDisableTiming);
            if (created) return created;
        }
    }
    if (pin == 3) {
        for (int slot = 0; slot < 4; ++slot) {
            cudaError_t created = cudaEventCreateWithFlags(&downloaded[slot], cudaEventDisableTiming);
            if (created) return created;
        }
    }
    StreamEvent ready, done;
    cudaError_t status = ready.create();
    if (status) return status;
    status = done.create();
    if (status) return status;
    status = cudaMemsetAsync(flag, 0, sizeof(int), main);
    if (status) return status;
    int l3_ring_idx = 0;
    for (int band = 0; band <= bands; ++band) {
        const bool seam = band == bands;
        const int first = band == 0 ? 0 : initial + (band - 1) * band_rows;
        const int last = initial + band * band_rows;
        if (!seam) {
            const long offset = static_cast<long>(first) * width;
            const long padded_offset = static_cast<long>(first) * stride;
            const int rows = last - first;
            const size_t bytes = sizeof(double) * width * (last - first);
            const long cells = static_cast<long>(width) * (last - first);
            if (pin >= 2) {
                const int out_slot = band & 3;
                if (pending_output[out_slot]) {
                    status = cudaEventSynchronize(downloaded[out_slot]);
                    if (status) return status;
                    const float* completed = stage_out0 + static_cast<long>(out_slot) * out_stride;
                    convert_float_to_double_padded_host(
                        completed, pending_result[out_slot], pending_rows[out_slot], width, stride);
                    pending_output[out_slot] = false;
                }
                if (use_precast) {
                    status = precast->wait_band(band);
                    if (status) return status;
                    status = cudaMemcpyAsync(field32 + padded_offset, stage0 + padded_offset,
                                             sizeof(float) * stride * rows,
                                             cudaMemcpyHostToDevice, upload);
                    if (status) return status;
                } else {
                    const int sub_rows = (width >= 1800) ? 64 : 128;
                    for (int r0 = 0; r0 < rows; r0 += sub_rows) {
                        const int nr = std::min(sub_rows, rows - r0);
                        const int slot = l3_ring_idx++ & 1;
                        float* destination = slot == 0 ? stage0 : stage1;
                        if (stage_used[slot]) {
                            status = cudaEventSynchronize(uploaded[slot]);
                            if (status) return status;
                        }
                        const double* source = host + static_cast<long>(first + r0) * width;
                        cast_normal_rows_l3(source, destination, nr, width, stride, 2);
                        status = cudaMemcpyAsync(
                            field32 + static_cast<long>(first + r0) * stride, destination,
                            sizeof(float) * stride * nr, cudaMemcpyHostToDevice, upload);
                        if (status) return status;
                        status = cudaEventRecord(uploaded[slot], upload);
                        if (status) return status;
                        stage_used[slot] = true;
                    }
                }
            } else {
                status = cudaMemcpyAsync(field64 + offset, host + offset, bytes,
                                         cudaMemcpyHostToDevice, upload);
            }
            if (status) return status;
            status = ready.handoff(upload, main);
            if (status) return status;
            if (count > 0) {
                if (pin >= 2) {
                    deposit_band_float<<<(count + 127) / 128, 128, 0, main>>>(
                        field32, energy, coords, count, stride, first, last);
                } else {
                    deposit_band<<<(count + 127) / 128, 128, 0, main>>>(
                        field64, energy, coords, count, width, first, last);
                }
                status = cudaGetLastError();
                if (status) return status;
            }
            if (pin < 2) {
                convert_band_to_float_padded<<<(cells + 255) / 256, 256, 0, main>>>(
                    field64 + offset, field32 + padded_offset, rows, width, stride);
                status = cudaGetLastError();
                if (status) return status;
            }
        }
        float* input = field32;
        float* output = buffer32;
        bool used_graph = false;
        if (graph_mode) {
            unsigned int dt_bits = 0;
            std::memcpy(&dt_bits, &dt32, sizeof(dt_bits));
            const BandGraphKey key{field32, buffer32, flag, height, width, steps, variant,
                                   seam ? 1 : 0, first, last, dt_bits};
            cudaGraphExec_t exec = nullptr;
            status = get_band_graph(key, depth, dt32, &exec);
            if (status == cudaSuccess) {
                status = cudaGraphLaunch(exec, main);
                if (status) return status;
                if (band_graph_launches(depth, steps, seam, first, last) & 1) input = buffer32;
                used_graph = true;
            } else {
                band_graphs_supported = false;
                graph_mode = 0;
                status = cudaSuccess;
                cudaGetLastError();
            }
        }
        if (!used_graph) {
            for (int step = depth; step <= steps; step += depth) {
                const int start = seam ? -step : std::max(step, first - step);
                const int rows = seam ? 2 * step : last - step - start;
                if (rows <= 0) break;
                status = launch_fast_variant(input, output, height, width, dt32, start,
                                             rows, variant, flag, main);
                if (status) return status;
                std::swap(input, output);
            }
        }
        const int row = std::max(steps, first - steps);
        if (seam) {
            const long cells = static_cast<long>(width) * steps;
            const long offset = static_cast<long>(height - steps) * width;
            const long padded_offset = static_cast<long>(height - steps) * stride;
            convert_band_to_double_padded<<<(cells + 255) / 256, 256, 0, main>>>(
                input + padded_offset, field64 + offset, steps, width, stride);
            convert_band_to_double_padded<<<(cells + 255) / 256, 256, 0, main>>>(
                input, field64, steps, width, stride);
            status = cudaGetLastError();
            if (status) return status;
            status = done.handoff(main, download);
            if (status) return status;
            const size_t bytes = sizeof(double) * cells;
            status = cudaMemcpyAsync(result + offset, field64 + offset, bytes, cudaMemcpyDeviceToHost,
                                     download);
            if (status) return status;
            status = cudaMemcpyAsync(result, field64, bytes, cudaMemcpyDeviceToHost, download);
            if (status) return status;
        } else if (row < last - steps) {
            const int rows = last - steps - row;
            const long cells = static_cast<long>(width) * rows;
            const long offset = static_cast<long>(row) * width;
            const long padded_offset = static_cast<long>(row) * stride;
            if (pin == 3) {
                const int slot = band & 3;
                float* destination = stage_out0 + static_cast<long>(slot) * out_stride;
                status = done.handoff(main, download);
                if (status) return status;
                status = cudaMemcpyAsync(destination, input + padded_offset,
                                         sizeof(float) * stride * rows,
                                         cudaMemcpyDeviceToHost, download);
                if (status) return status;
                status = cudaEventRecord(downloaded[slot], download);
                if (status) return status;
                pending_output[slot] = true;
                pending_result[slot] = result + offset;
                pending_cells[slot] = cells;
                pending_rows[slot] = rows;
            } else {
                convert_band_to_double_padded<<<(cells + 255) / 256, 256, 0, main>>>(
                    input + padded_offset, field64 + offset, rows, width, stride);
                status = cudaGetLastError();
                if (status) return status;
                status = done.handoff(main, download);
                if (status) return status;
                const size_t bytes = sizeof(double) * cells;
                status = cudaMemcpyAsync(result + offset, field64 + offset, bytes,
                                         cudaMemcpyDeviceToHost, download);
                if (status) return status;
            }
        } else {
            status = done.handoff(main, download);
            if (status) return status;
        }
    }
    status = done.handoff(download, main);
    if (status) return status;
    for (int slot = 0; slot < 4; ++slot) {
        if (pending_output[slot]) {
            status = cudaEventSynchronize(downloaded[slot]);
            if (status) return status;
            const float* completed = stage_out0 + static_cast<long>(slot) * out_stride;
            double* destination_result = pending_result[slot];
            convert_float_to_double_padded_host(
                completed, destination_result, pending_rows[slot], width, stride);
            pending_output[slot] = false;
        }
    }
    if (registered) {
        cudaEvent_t finished;
        if (cudaEventCreateWithFlags(&finished, cudaEventDisableTiming) == cudaSuccess) {
            cudaEventRecord(finished, upload);
            cudaEventSynchronize(finished);
            cudaEventDestroy(finished);
        }
        cudaHostUnregister(const_cast<double*>(host));
    }
    for (int slot = 0; slot < 2; ++slot) {
        if (uploaded[slot]) {
            if (stage_used[slot]) cudaEventSynchronize(uploaded[slot]);
            cudaEventDestroy(uploaded[slot]);
        }
        if (downloaded[slot]) cudaEventDestroy(downloaded[slot]);
    }
    return status;
}

#include "v150_engine.cuh"
