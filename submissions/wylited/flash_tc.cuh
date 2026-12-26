#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "legacyflow.h"
#include "stencil_fast.cuh"

namespace ftc {

static constexpr double FEATURE_SCALE = 268435456.0; // 2^28
static constexpr unsigned DIR_BITS = 14;
static constexpr unsigned DIR_BINS = 1u << DIR_BITS;
static constexpr unsigned DIR_LIMIT = 16;
static constexpr int V100_SMS = 80;
static constexpr float PILOT_RATIO = 3.35f / 2.95f;
static constexpr int P_SLOTS = 8;
static constexpr int DENSE_ROW_CAP = 64;
static constexpr int DENSE_SPLITS = 16;

struct TensorTile {
    float value[8];
    __device__ __forceinline__ void add(uint2 a, uint2 b) {
        asm(
            "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
            : "+f"(value[0]), "+f"(value[1]), "+f"(value[2]), "+f"(value[3]),
              "+f"(value[4]), "+f"(value[5]), "+f"(value[6]), "+f"(value[7])
            : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
    }
};

__device__ __forceinline__ void mix_values(TensorTile& sum, uint2 a, uint2 b) {
    asm(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(sum.value[0]), "+f"(sum.value[1]), "+f"(sum.value[2]), "+f"(sum.value[3]),
          "+f"(sum.value[4]), "+f"(sum.value[5]), "+f"(sum.value[6]), "+f"(sum.value[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ uint2 low_words(uint4 v) { return make_uint2(v.x, v.y); }
__device__ __forceinline__ uint2 high_words(uint4 v) { return make_uint2(v.z, v.w); }

__device__ __forceinline__ unsigned half_pair(float a, float b) {
    __half2 p = __floats2half2_rn(a, b);
    return __half_as_ushort(p.x) | (static_cast<unsigned>(__half_as_ushort(p.y)) << 16);
}

__device__ __forceinline__ int stripe(int row, int vec) { return row ^ ((vec & 1) << 2); }

__device__ __forceinline__ uint2 gather_row(unsigned lo, unsigned hi, int lane) {
    bool second = (lane & 2) != 0;
    unsigned other = __shfl_xor_sync(0xffffffffu, second ? lo : hi, 2);
    return second ? make_uint2(other, hi) : make_uint2(lo, other);
}

__device__ __forceinline__ double warp_sum_d(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void atomic_max_float(float* addr, float val) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i;
    while (__int_as_float(old) < val) {
        int assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
        if (old == assumed) break;
    }
}

static inline int feature_rows(int) { return 256; }

static inline bool diverse_keys(const double* p, int n, int d, double metric_norm2, float& spread) {
    constexpr int samples = 64;
    double dot2 = 0.0, power = 0.0, norm_product = 0.0;
    double means[128] = {};
    for (int i = 0; i < samples; ++i) {
        const double* u = p + static_cast<size_t>((2 * i + 1) * n / (2 * samples)) * d;
        const double* v = p + static_cast<size_t>((i * 104729 + 31) % n) * d;
        double a = 0.0, b = 0.0, dot = 0.0;
        for (int j = 0; j < d; ++j) {
            a += u[j] * u[j];
            b += v[j] * v[j];
            dot += u[j] * v[j];
            means[j] += u[j] + v[j];
        }
        dot2 += dot * dot;
        power += a + b;
        norm_product += a * b;
    }
    power /= static_cast<double>(2 * samples * d);
    spread = static_cast<float>(std::sqrt(power));
    double common = 0.0;
    for (int j = 0; j < d; ++j) common += means[j] * means[j];
    common /= static_cast<double>(4 * samples * samples * d);
    return (common < 0.018 * power) && (norm_product > 0.0) &&
           (dot2 * d < 4.0 * norm_product) &&
           (power * power * metric_norm2 >= 11.5 * d);
}

static inline bool mixed_background(const double* grid, size_t cells) {
    if (cells < 8) return false;
    constexpr int samples = 64;
    double sum = 0.0, sq = 0.0;
    const size_t groups = cells / 8;
    for (int i = 0; i < samples; ++i) {
        size_t loc = static_cast<size_t>(i) * samples + static_cast<size_t>((i * 149 + 79) % samples);
        size_t first = (loc * groups / (samples * samples)) * 8;
        double local = 0.0;
        for (int j = 0; j < 8; ++j) local += grid[first + j];
        sum += local;
        sq += local * local;
    }
    return (sum > -0.15 * (8 * samples)) && (sq <= 0.25 * 64 * samples);
}

static inline bool eligible(
    const double* P,
    const double* M,
    const double* grid,
    int N,
    int D,
    int H,
    int W,
    size_t cells,
    int steps,
    double dt,
    bool force_fp64_attn,
    float& out_spread) {
    if (force_fp64_attn) return false;
    if (std::getenv("LF_NO_FLASH_TC") != nullptr) return false;
    if (H < 64 || W < 128 || cells < 65536) return false;
    if (N < 1536 || N > 16384 || D < 56 || D > 128) return false;
    const double t = static_cast<double>(steps) * dt;
    if (!(steps > 0 && steps <= 512 && dt > 0.0 && dt <= 0.25 && t >= 0.3 && t <= 12.0)) return false;
    double m2 = 0.0;
    const size_t mlen = static_cast<size_t>(D) * D;
    for (size_t i = 0; i < mlen; ++i) {
        double v = M[i];
        if (!std::isfinite(v)) return false;
        m2 += v * v;
    }
    if (m2 < 0.09 * static_cast<double>(mlen) || m2 > 0.5625 * static_cast<double>(mlen)) return false;
    if (!diverse_keys(P, N, D, m2, out_spread)) return false;
    if (!mixed_background(grid, cells)) return false;
    // Quick check against massive negative grid cancellation (exact 5x6 check also runs on GPU).
    return true;
}

struct PairData {
    bool concentrated;
    bool one_slice;
    float* norms;
    float* secondary;
    float2* extra_stats;
    unsigned* directions;
    unsigned* dir_hist;
    int tiles_per_block;
    int prefix;
    uint4* query;
    uint4* key;
    float* bias;
    int* values;
    const int64_t* coords;
    double* deposits;
    int width;
    float* tail;
    float* mass;
    unsigned* bitmap;
    int* dense_rows;
    int* dense_cnt;
    double* dense_part;
    float marg_min;
    float marg_shift;
    float rep_base;
};

__global__ void expand_norms_kernel(
    const int32_t* __restrict__ input,
    double* __restrict__ output,
    float* __restrict__ norms,
    unsigned* __restrict__ directions,
    int first,
    int count,
    int d) {
    int local = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (local >= count) return;
    int row = first + local;
    float sum = 0.0f;
    float proj = 0.0f;
    #pragma unroll
    for (int j = 0; j < 128; j += 32) {
        if (j + lane < d) {
            int k = row * d + j + lane;
            double x = static_cast<double>(input[k]) * (1.0 / FEATURE_SCALE);
            output[k] = x;
            float xf = static_cast<float>(x);
            sum += xf * xf;
            proj += xf;
        }
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, s);
    unsigned signs = __ballot_sync(0xffffffffu, proj < 0.0f);
    if (lane == 0) {
        norms[row] = sum;
        directions[row] = signs;
    }
}

template <int dim>
__global__ void prepare_flash_pairs_kernel(
    const int32_t* __restrict__ p_i32,
    const double* __restrict__ q,
    PairData data,
    int length,
    int d,
    float spread,
    int* __restrict__ invalid,
    int begin) {
    int lane = threadIdx.x & 31;
    int row = begin + ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    constexpr int vectors = dim / 8;
    constexpr int batch = 64;
    int sorted = row;
    if (row < (length / batch) * batch) {
        int start = (row / batch) * batch;
        float own = data.norms[row];
        int earlier = 0;
        #pragma unroll
        for (int i = 0; i < batch; i += 32) {
            int pos = start + i + lane;
            float other = data.norms[pos];
            unsigned mask = __ballot_sync(0xffffffffu, other > own || (other == own && pos < row));
            earlier += __popc(mask);
        }
        int from = data.prefix, stop = length;
        if (row < data.prefix) {
            int half = data.prefix / 2;
            from = (row < half) ? 0 : half;
            stop = from + half;
        }
        sorted = from + earlier * ((stop - from) / batch) + (row - from) / batch;
    }
    float q2 = 0.0f, p2 = 0.0f, max_key = 0.0f, max_query = 0.0f;
    #pragma unroll
    for (int which = 0; which < 2; ++which) {
        uint4* buffer = which ? data.query : data.key;
        unsigned digits[4] = {}, remainder[4] = {};
        if (lane < vectors) {
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                int col = lane * 8 + pair * 2;
                float a, b;
                if (which) {
                    a = (col < d) ? static_cast<float>(q[static_cast<size_t>(row) * d + col]) : 0.0f;
                    b = (col + 1 < d) ? static_cast<float>(q[static_cast<size_t>(row) * d + col + 1]) : 0.0f;
                    q2 += a * a + b * b;
                    max_query = fmaxf(max_query, fmaxf(fabsf(a), fabsf(b)));
                    constexpr float alpha = 0.125f;
                    constexpr float conv = 0x1.715476p+0f / (1.0f + alpha * alpha);
                    a *= conv;
                    b *= conv;
                } else {
                    int x = (row < length && col < d) ? p_i32[static_cast<size_t>(row) * d + col] : 0;
                    int y = (row < length && col + 1 < d) ? p_i32[static_cast<size_t>(row) * d + col + 1] : 0;
                    *reinterpret_cast<int2*>(data.values + static_cast<size_t>(sorted) * dim + col) = make_int2(x, y);
                    a = static_cast<float>(x) * static_cast<float>(1.0 / FEATURE_SCALE);
                    b = static_cast<float>(y) * static_cast<float>(1.0 / FEATURE_SCALE);
                    p2 += a * a + b * b;
                    max_key = fmaxf(max_key, fmaxf(fabsf(a), fabsf(b)));
                }
                __half2 first = __floats2half2_rn(a, b);
                float2 approx = __half22float2(first);
                digits[pair] = __half_as_ushort(first.x) | (static_cast<unsigned>(__half_as_ushort(first.y)) << 16);
                remainder[pair] = half_pair(0.125f * a + 8.0f * (a - approx.x),
                                            0.125f * b + 8.0f * (b - approx.y));
            }
            int position = which ? row : sorted;
            int group = which ? 16 : 32;
            int index = which ? ((row % 16) ^ ((row & 8) >> 1)) : (position % 32);
            int dest = (position / group) * (2 * vectors * group) + lane * group + stripe(index, lane);
            buffer[dest] = make_uint4(digits[0], digits[1], digits[2], digits[3]);
            buffer[dest + vectors * group] = make_uint4(remainder[0], remainder[1], remainder[2], remainder[3]);
        }
    }
    #pragma unroll
    for (int k = 8; k > 0; k >>= 1) {
        q2 += __shfl_xor_sync(0xffffffffu, q2, k);
        p2 += __shfl_xor_sync(0xffffffffu, p2, k);
        max_key = fmaxf(max_key, __shfl_xor_sync(0xffffffffu, max_key, k));
        max_query = fmaxf(max_query, __shfl_xor_sync(0xffffffffu, max_query, k));
    }
    if (lane == 0) {
        constexpr float log2e = 0x1.715476p+0f;
        data.bias[row] = fminf(37.0f, 2.95f * log2e * spread * sqrtf(q2));
        if (row < length) {
            unsigned signs = data.directions[row];
            unsigned lo = signs & (DIR_BINS - 1);
            unsigned hi = signs >> (32 - DIR_BITS);
            unsigned a = atomicAdd(data.dir_hist + lo, 1u);
            unsigned b = atomicAdd(data.dir_hist + DIR_BINS + hi, 1u);
            if (a >= DIR_LIMIT - 1 || b >= DIR_LIMIT - 1) atomicExch(invalid, 1);
            if (!(p2 <= 256.0f && q2 <= 130.0f && max_key < 7.5f && max_query <= 4.5f &&
                  max_key * max_key < 0.5f * p2 && max_query * max_query < 0.5f * q2)) {
                atomicExch(invalid, 1);
            }
        }
    }
}

template <int dim, int warps, bool partial, bool prefetch, bool OneSlice = false, bool DynSmem = false, bool AtomicMerge = false>
__device__ __forceinline__ void stream_range(
    PairData data, int particles, int n, float gap, int* invalid, int block, int first, int end) {
    constexpr int vectors = dim / 8;
    constexpr int key_slices = OneSlice ? 1 : 2;
    constexpr int key_words = key_slices * 32 * vectors;
    constexpr int shared_vectors = (DynSmem || OneSlice) ? vectors : ((dim == 128 && warps >= 4) ? 8 : vectors);
    constexpr int query_slices = (DynSmem && !OneSlice) ? 2 : 1;
    constexpr int query_words = query_slices * 16 * shared_vectors;
    constexpr int tiles = prefetch ? 2 : 1;
    constexpr int static_words = (DynSmem && !OneSlice) ? 1 : (warps * query_words + tiles * key_words);
    __shared__ uint4 static_cache[static_words];
    extern __shared__ uint4 dyn_cache[];
    uint4* cache = (DynSmem && !OneSlice) ? dyn_cache : static_cache;

    int lane = threadIdx.x & 31;
    int group = threadIdx.x >> 5;
    int row_start = 16 * (block * warps + group);
    uint4* queries = cache + group * query_words;
    uint4* keys = cache + warps * query_words;
    #pragma unroll
    for (int i = lane; i < query_words; i += 32) {
        queries[i] = data.query[row_start * 2 * vectors + i];
    }

    int upper = (lane >> 2) & 4;
    int input_row = (lane & 3) + upper + 2 * (lane & 4);
    int input_key = (lane & 3) + upper + (lane & 8);
    int first_row = row_start + input_row - (lane & 2);
    int first_key = (lane & 2) + (lane & 8);
    float base[2] = {data.bias[first_row], data.bias[first_row + 2]};
    float peak[2] = {-1.0e30f, -1.0e30f};
    bool combine = (!AtomicMerge) && (data.prefix > 0) && (row_start < data.prefix) && (first == data.prefix);
    if constexpr (AtomicMerge) {
        if (data.prefix > 0 && row_start < data.prefix) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                peak[i] = data.norms[first_row + 2 * i];
            }
        }
    } else if (combine) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int row = first_row + 2 * i;
            peak[i] = fmaxf(data.norms[row], data.extra_stats[row].x);
        }
    }
    float pilot[2] = {base[0] * PILOT_RATIO, base[1] * PILOT_RATIO};
    float margin[2], ceiling[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float adjusted = gap - base[i] * (1.5f / 2.95f);
        if constexpr (dim <= 96) {
            ceiling[i] = pilot[i] + (data.concentrated ? 0.0f : base[i] * (0.2f / 2.95f));
        }
        float repeated = data.rep_base - fminf(1.0f, fmaxf(0.0f, (base[i] - 12.0f) * 0.25f));
        margin[i] = OneSlice ? 16.0f : (data.concentrated ? repeated : fmaxf(data.marg_min, fminf(15.4f, adjusted - data.marg_shift)));
    }

    constexpr bool use_res_regs = (!OneSlice && !DynSmem);
    constexpr int keep = use_res_regs ? (prefetch ? ((dim == 128 && warps == 4) ? 8 : vectors) : 4) : 0;
    uint4 residual[keep ? keep : 1];
    const uint4* low = data.query + row_start * 2 * vectors + 16 * vectors;
    if constexpr (use_res_regs) {
        #pragma unroll
        for (int f = 0; f < keep; ++f) {
            residual[f] = low[f * 16 + stripe(input_row ^ ((input_row & 8) >> 1), f)];
        }
    }
    constexpr int extra = vectors - shared_vectors;
    uint4 high[extra ? extra : 1];
    if constexpr (extra > 0) {
        #pragma unroll
        for (int f = shared_vectors; f < vectors; ++f) {
            int qi = f * 16 + stripe(input_row ^ ((input_row & 8) >> 1), f);
            high[f - shared_vectors] = data.query[row_start * 2 * vectors + qi];
        }
    }

    float total[2] = {};
    TensorTile output[dim / 16] = {};
    if constexpr (prefetch) {
        #pragma unroll
        for (int i = threadIdx.x; i < key_words; i += warps * 32) {
            keys[i] = data.key[first * 2 * vectors + i];
        }
    }
    constexpr int per_lane = key_words / (warps * 32);
    static_assert(per_lane * warps * 32 == key_words, "key_words must divide warps*32");

    for (int start = first; start < end; start += 32) {
        uint4 lookahead[per_lane];
        if constexpr (prefetch) {
            int next = min(end - 32, start + 32) * 2 * vectors;
            #pragma unroll
            for (int j = 0; j < per_lane; ++j) {
                lookahead[j] = data.key[next + threadIdx.x + j * warps * 32];
            }
        } else {
            __syncthreads();
            #pragma unroll
            for (int i = threadIdx.x; i < key_words; i += warps * 32) {
                keys[i] = data.key[start * 2 * vectors + i];
            }
        }
        __syncthreads();
        TensorTile dot[2] = {};
        #pragma unroll
        for (int f = 0; f < vectors; ++f) {
            int qi = f * 16 + stripe(input_row ^ ((input_row & 8) >> 1), f);
            uint4 qv = (f < shared_vectors) ? queries[qi] : high[f - shared_vectors];
            if constexpr (OneSlice) {
                int ki0 = f * 32 + stripe(input_key, f);
                #pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    uint4 pv = keys[ki0 + tile * 16];
                    dot[tile].add(low_words(qv), low_words(pv));
                    dot[tile].add(high_words(qv), high_words(pv));
                }
            } else {
                uint4 rv = DynSmem ? queries[qi + 16 * vectors]
                                   : ((f < keep) ? residual[f] : __ldg(low + qi));
                int ki0 = f * 32 + stripe(input_key, f);
                #pragma unroll
                for (int tile = 0; tile < 2; ++tile) {
                    uint4 pv = keys[ki0 + tile * 16];
                    uint4 sv = keys[ki0 + tile * 16 + 32 * vectors];
                    dot[tile].add(low_words(qv), low_words(pv));
                    dot[tile].add(high_words(qv), high_words(pv));
                    dot[tile].add(low_words(rv), low_words(sv));
                    dot[tile].add(high_words(rv), high_words(sv));
                }
            }
        }

        if constexpr (OneSlice) {
            constexpr float ONE_SLICE_CORR = 65.0f / 64.0f;
            #pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) dot[tile].value[k] *= ONE_SLICE_CORR;
            }
        }

        unsigned selected[2] = {};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float floor = pilot[i];
            if constexpr (dim <= 96) {
                floor = fminf(ceiling[i], fmaxf(pilot[i], peak[i] + 1.35f));
            } else if (!data.concentrated) {
                float headroom = fmaxf(0.0f, peak[i] - floor + 1.35f);
                floor += fminf(base[i] * (0.2f / 2.95f), headroom);
            }
            float cutoff = fminf(base[i], fmaxf(peak[i], floor) - margin[i]);
            float best = peak[i];
            float subtotal = 0.0f;
            #pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int idx = 2 * i + (k & 1) + 2 * (k & 2);
                    float value = dot[tile].value[idx];
                    int key = start + first_key + tile * 16 + (k & 1) + 2 * (k & 2);
                    if (partial && key >= particles) value = -1.0e30f;
                    bool choose = value >= cutoff;
                    selected[i] |= static_cast<unsigned>(choose) << (tile * 16 + (k & 1) + 2 * (k & 2));
                    float exponent = choose ? -1.0e30f : (value + (15.0f - base[i]));
                    float weight;
                    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(weight) : "f"(exponent));
                    best = fmaxf(best, value);
                    subtotal += weight;
                    dot[tile].value[idx] = weight;
                }
            }
            best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 2));
            best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 8));
            peak[i] = best;
            total[i] += subtotal;
        }
        uint2 combined = gather_row(selected[0], selected[1], lane);
        unsigned bits = (combined.x | (combined.y << 2)) << (lane & 8);
        bits |= __shfl_xor_sync(0xffffffffu, bits, 8);
        if (!(lane & 8)) {
            data.bitmap[static_cast<size_t>(row_start) * (n / 32) +
                        static_cast<size_t>(input_row / 4) * (n / 32 * 4) +
                        static_cast<size_t>(start / 32) * 4 + (input_row & 3)] = bits;
        }

        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            uint2 pair[2];
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float* weights = dot[tile].value + k * 4;
                pair[k] = gather_row(half_pair(weights[0], weights[1]),
                                     half_pair(weights[2], weights[3]), lane);
            }
            uint2 other_pair[2];
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                other_pair[k] = make_uint2(__shfl_xor_sync(0xffffffffu, pair[k].x, 8),
                                           __shfl_xor_sync(0xffffffffu, pair[k].y, 8));
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint2 weight = (k < 2) ? pair[k] : other_pair[k - 2];
                #pragma unroll
                for (int f = 0; f < dim / 16; ++f) {
                    int vector = 2 * f + ((lane & 8) >> 3);
                    int r = tile * 16 + ((k * 4) ^ (lane & 8)) + (lane & 3);
                    int idx = vector * 32 + stripe(r, vector);
                    uint2 values = reinterpret_cast<const uint2*>(keys)[2 * idx + upper / 4];
                    mix_values(output[f], weight, values);
                }
            }
        }
        if constexpr (prefetch) {
            int next_tile = (((start - first) / 32) + 1) & 1;
            keys = cache + warps * query_words + next_tile * key_words;
            #pragma unroll
            for (int j = 0; j < per_lane; ++j) {
                keys[threadIdx.x + j * warps * 32] = lookahead[j];
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int row = first_row + 2 * i;
        float sum = total[i];
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        if (!(lane & 10)) {
            if (first > 0) {
                if constexpr (AtomicMerge) {
                    atomic_max_float(&data.extra_stats[row].x, peak[i]);
                    atomicAdd(&data.extra_stats[row].y, sum);
                } else {
                    if (combine) {
                        float2 prev = data.extra_stats[row];
                        peak[i] = fmaxf(peak[i], prev.x);
                        sum += prev.y;
                    }
                    data.extra_stats[row] = make_float2(peak[i], sum);
                }
            } else {
                data.norms[row] = peak[i];
                data.mass[row] = sum;
            }
            if (row < particles && !(peak[i] < 86.0f)) atomicExch(invalid, 1);
        }
        #pragma unroll
        for (int f = 0; f < dim / 16; ++f) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int index = row * dim + f * 16 + first_key + 4 * j;
                float* pv = output[f].value + 2 * i + 4 * j;
                if constexpr (AtomicMerge) {
                    if (first > 0) {
                        atomicAdd(data.secondary + index, pv[0]);
                        atomicAdd(data.secondary + index + 1, pv[1]);
                    } else {
                        *reinterpret_cast<float2*>(data.tail + index) = make_float2(pv[0], pv[1]);
                    }
                } else {
                    float2* addr = reinterpret_cast<float2*>((first > 0 ? data.secondary : data.tail) + index);
                    float2 out_p = make_float2(pv[0], pv[1]);
                    if (combine) {
                        float2 old = *addr;
                        out_p.x += old.x;
                        out_p.y += old.y;
                    }
                    *addr = out_p;
                }
            }
        }
    }
}

template <int dim, int warps, bool partial, bool prefetch, bool split, bool OneSlice = false, bool DynSmem = false>
__global__ __launch_bounds__(32 * warps, prefetch ? 1 : 3)
void stream_pairs_kernel(PairData data, int particles, int n, float gap, int* invalid) {
    if constexpr (!split) {
        stream_range<dim, warps, partial, prefetch, OneSlice, DynSmem>(data, particles, n, gap, invalid, blockIdx.x, 0, n);
        return;
    }
    int tiles = n / 32;
    int index = blockIdx.x * data.tiles_per_block;
    int stop = min(index + data.tiles_per_block, n / (warps * 16) * tiles);
    while (index < stop) {
        int query = index / tiles;
        int offset = index - query * tiles;
        int count = min(stop - index, tiles - offset);
        stream_range<dim, warps, partial, prefetch, OneSlice, DynSmem>(data, particles, n, gap, invalid,
                                                                       query, 32 * offset, 32 * (offset + count));
        __syncthreads();
        index += count;
    }
}

__global__ void init_bal_p2_kernel(
    float2* __restrict__ extra_stats,
    float* __restrict__ secondary,
    int prefix,
    int n_pad,
    int dim) {
    const int n_rows = n_pad - prefix;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_rows) {
        extra_stats[prefix + tid] = make_float2(-1.0e30f, 0.0f);
    }
    const size_t sec_n = static_cast<size_t>(n_rows) * dim;
    const size_t base = static_cast<size_t>(prefix) * dim;
    for (size_t i = static_cast<size_t>(tid); i < sec_n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        secondary[base + i] = 0.0f;
    }
}

template <int dim, bool partial>
__global__ __launch_bounds__(256, 1)
void square_pairs_bal_kernel(PairData data, int particles, int n, float gap, int* invalid) {
    const int Q_pref = data.prefix / 128;
    const int Q_rem = (n - data.prefix) / 128;
    const int pref_tiles = (n - data.prefix) / 32;
    const int full_tiles = n / 32;
    const int q_pref_total = Q_pref * pref_tiles;
    const int total_tiles = q_pref_total + Q_rem * full_tiles;
    const int tpb = (total_tiles + V100_SMS - 1) / V100_SMS;
    int idx = static_cast<int>(blockIdx.x) * tpb;
    const int stop = min(idx + tpb, total_tiles);
    while (idx < stop) {
        int qblk, kt0, cnt;
        if (idx < q_pref_total) {
            qblk = idx / pref_tiles;
            int off = idx - qblk * pref_tiles;
            kt0 = (data.prefix / 32) + off;
            cnt = min(stop - idx, pref_tiles - off);
        } else {
            int ridx = idx - q_pref_total;
            qblk = Q_pref + ridx / full_tiles;
            int off = ridx - (qblk - Q_pref) * full_tiles;
            kt0 = off;
            cnt = min(stop - idx, full_tiles - off);
        }
        stream_range<dim, 8, partial, true, false, false, true>(
            data, particles, n, gap, invalid, qblk, 32 * kt0, 32 * (kt0 + cnt));
        __syncthreads();
        idx += cnt;
    }
}

template <int dim, bool partial, bool first_pass, bool DynSmem = false>
__global__ __launch_bounds__(256, 1)
void square_pairs_kernel(PairData data, int particles, int n, float gap, int* invalid) {
    int index = blockIdx.x;
    int half = data.prefix / 2;
    if constexpr (first_pass) {
        int begin = (index & 1) * half;
        stream_range<dim, 8, partial, true, false, DynSmem>(data, particles, n, gap, invalid, index / 2, begin, begin + half);
    } else {
        int paired = data.prefix / 128;
        int first = (index < paired) ? data.prefix : half;
        int end = n;
        int passes = (index + paired < n / 128) ? 2 : 1;
        #pragma unroll 1
        for (int pass = 0; pass < passes; ++pass) {
            stream_range<dim, 8, partial, true, false, DynSmem>(data, particles, n, gap, invalid, index, first, end);
            __syncthreads();
            index += paired;
            first = 0;
            end = half;
        }
    }
}

template <int dim>
static inline void launch_first_square(cudaStream_t stream, PairData data, int particles, int n, int* invalid) {
    float gap = 23.0f + 0.5f * log2f(static_cast<float>(n) / 8192.0f);
    square_pairs_kernel<dim, false, true, false><<<data.prefix / 64, 256, 0, stream>>>(data, particles, n, gap, invalid);
}

template <int dim, int warps, bool Fp32Pool = true>
__global__ __launch_bounds__(32 * warps, (dim == 128) ? ((warps == 8) ? 4 : 7) : ((warps == 4) ? 7 : 4))
void flash_tc_refine_kernel(
    const int32_t* __restrict__ p,
    const double* __restrict__ q,
    double* __restrict__ energy,
    PairData data,
    int n,
    int d,
    int particles,
    int* __restrict__ invalid) {
    constexpr int lanes = (dim == 64) ? 8 : 16;
    constexpr int pack = (dim % (lanes * 4) == 0) ? 4 : 2;
    constexpr int width = dim / lanes;
    constexpr int parallel = 32 / lanes;
    int lane = threadIdx.x & 31;
    int group = threadIdx.x >> 5;
    int row = blockIdx.x;

    double query[width];
    using PoolT = typename std::conditional<Fp32Pool, float, double>::type;
    PoolT pool[width] = {};
    #pragma unroll
    for (int j = 0; j < width; ++j) {
        int f = pack * (lane % lanes + lanes * (j / pack)) + (j % pack);
        query[j] = (f < d) ? (__ldcs(q + static_cast<size_t>(row) * d + f) * (dim > 64 ? 0x1.71547652b82fep-28 : 0x1p-28)) : 0.0;
    }

    const unsigned* bitmap = data.bitmap + static_cast<size_t>(row / 4) * (n / 32 * 4) + (row & 3);
    constexpr int limit = 2048;
    __shared__ unsigned short selected[limit];
    __shared__ unsigned count;
    if (threadIdx.x == 0) count = 0;
    __syncthreads();
    int tiles = n / 32;
    int tiles_aligned = (tiles + 31) & ~31;
    for (int tile = threadIdx.x; tile < tiles_aligned; tile += 32 * warps) {
        unsigned mask = (tile < tiles) ? __ldcs(bitmap + 4 * tile) : 0u;
        int c = __popc(mask);
        int pref = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int t = __shfl_up_sync(0xffffffffu, pref, off);
            if (lane >= off) pref += t;
        }
        unsigned warp_base = 0u;
        if (lane == 31 && pref > 0) {
            warp_base = atomicAdd(&count, static_cast<unsigned>(pref));
        }
        unsigned base = __shfl_sync(0xffffffffu, warp_base, 31);
        if (mask) {
            unsigned next = base + static_cast<unsigned>(pref - c);
            while (mask && next < limit) {
                selected[next++] = static_cast<unsigned short>(32 * tile + __ffs(mask) - 1);
                mask &= mask - 1;
            }
        }
    }
    __syncthreads();

    int first_tile = (row / 128) * tiles;
    bool split = (data.prefix > 0) || (data.tiles_per_block > 0 &&
                 (first_tile / data.tiles_per_block != (first_tile + tiles - 1) / data.tiles_per_block));
    float2 stats = split ? data.extra_stats[row] : make_float2(-1.0e30f, 0.0f);
    float pilot = data.bias[row] * PILOT_RATIO;
    bool dense = (count > limit) || (fmaxf(data.norms[row], stats.x) < pilot - 2.1f);
    __shared__ bool sh_offload;
    if (dense && data.dense_rows != nullptr && data.dense_cnt != nullptr) {
        if (threadIdx.x == 0) {
            int pos = atomicAdd(data.dense_cnt, 1);
            sh_offload = (pos < DENSE_ROW_CAP);
            if (sh_offload) data.dense_rows[pos] = row;
        }
        __syncthreads();
        if (sh_offload) return;
    }
    unsigned work = dense ? static_cast<unsigned>(particles) : count;
    double mass = 0.0;

    auto load_keys = [&](int batch, int (&key)[width]) {
        int i = batch + lane / lanes;
        int col = (static_cast<unsigned>(i) < work) ? (dense ? i : static_cast<int>(selected[i])) : 0;
        #pragma unroll
        for (int j = 0; j < width; j += pack) {
            const int32_t* src = p + static_cast<size_t>(col) * dim + pack * (lane % lanes) + lanes * j;
            if constexpr (pack == 4) {
                int4 v = *reinterpret_cast<const int4*>(src);
                key[j] = v.x; key[j + 1] = v.y; key[j + 2] = v.z; key[j + 3] = v.w;
            } else {
                int2 v = *reinterpret_cast<const int2*>(src);
                key[j] = v.x; key[j + 1] = v.y;
            }
        }
    };

    int ahead[width];
    if constexpr (dim > 64) load_keys(group * parallel, ahead);
    constexpr int batches = (dim == 64) ? 2 : 1;
    #pragma unroll batches
    for (int batch = group * parallel; static_cast<unsigned>(batch) < work; batch += warps * parallel) {
        int i = batch + lane / lanes;
        int key[width];
        if constexpr (dim > 64) {
            #pragma unroll
            for (int j = 0; j < width; ++j) key[j] = ahead[j];
            load_keys(batch + warps * parallel, ahead);
        } else {
            load_keys(batch, key);
        }
        double score = 0.0;
        #pragma unroll
        for (int j = 0; j < width; ++j) score += query[j] * static_cast<double>(key[j]);
        #pragma unroll
        for (int k = lanes / 2; k > 0; k >>= 1) score += __shfl_xor_sync(0xffffffffu, score, k);
        double weight;
        if constexpr (dim > 64) {
            double whole = score + 0x1.8p52;
            int shift = __double2loint(whole);
            float frac = static_cast<float>(score - (whole - 0x1.8p52));
            float power;
            asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(power) : "f"(frac));
            unsigned delta = static_cast<unsigned>(max(-90, min(90, shift))) << 23;
            weight = __uint_as_float(__float_as_uint(power) + delta);
        } else {
            double z = fmin(fmax(score, -61.0), 61.0) * 0x1.71547652b82fep+0;
            double whole = z + 0x1.8p52;
            float frac = static_cast<float>(z - (whole - 0x1.8p52));
            double factor = __hiloint2double((1023 + __double2loint(whole)) << 20, 0);
            float power;
            asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(power) : "f"(frac));
            weight = factor * static_cast<double>(power);
        }
        if (static_cast<unsigned>(i) >= work) weight = 0.0;
        mass += weight;
        #pragma unroll
        for (int j = 0; j < width; ++j) {
            if constexpr (Fp32Pool) pool[j] = fmaf(static_cast<float>(weight), static_cast<float>(key[j]), pool[j]);
            else pool[j] += weight * static_cast<double>(key[j]);
        }
    }

    __shared__ double partial[warps][dim + 1];
    #pragma unroll
    for (int step = lanes; step < 32; step *= 2) {
        mass += __shfl_xor_sync(0xffffffffu, mass, step);
        #pragma unroll
        for (int j = 0; j < width; ++j) pool[j] += __shfl_xor_sync(0xffffffffu, pool[j], step);
    }
    if (lane < lanes) {
        #pragma unroll
        for (int j = 0; j < width; ++j) {
            int f = pack * (lane + lanes * (j / pack)) + (j % pack);
            partial[group][f] = static_cast<double>(pool[j]) * (1.0 / FEATURE_SCALE);
        }
    }
    if (lane == 0) partial[group][dim] = mass;
    __syncthreads();
    if (group != 0) return;

    double total = 0.0;
    double scale = dense ? 0.0 : exp2(static_cast<double>(data.bias[row]) - 15.0);
    double light = (static_cast<double>(data.mass[row]) + static_cast<double>(stats.y)) * scale;
    #pragma unroll
    for (int j = 0; j < warps; ++j) total += partial[j][dim];
    total += light;
    double norm = 0.0;
    #pragma unroll
    for (int j = 0; j < dim / 32; ++j) {
        int f = j * 32 + lane;
        int index = row * dim + f;
        double tail = static_cast<double>(data.tail[index]);
        if (split) tail += static_cast<double>(data.secondary[index]);
        double val = scale * tail;
        #pragma unroll
        for (int k = 0; k < warps; ++k) val += partial[k][f];
        if (f < d) norm += val * val;
    }
    norm = warp_sum_d(norm);
    if (lane == 0) {
        double value = norm / (total * total);
        const double max_light = data.one_slice ? 0.02 : 0.6;
        if (!(total > 0.0 && light < max_light * total && value > 3.0 && value <= 256.0 && isfinite(value))) {
            atomicExch(invalid, 1);
            return;
        }
        energy[row] = value;
        if (data.deposits) {
            int64_t pos = data.coords[2 * static_cast<size_t>(row)] * data.width +
                          data.coords[2 * static_cast<size_t>(row) + 1];
            atomicAdd(data.deposits + pos, value);
        }
    }
}

template <int dim>
__global__ __launch_bounds__(128, 4)
void refine_dense_stage1_kernel(
    const int32_t* __restrict__ p,
    const double* __restrict__ q,
    PairData data,
    int d,
    int particles) {
    const int cnt = min(*data.dense_cnt, DENSE_ROW_CAP);
    if (cnt <= 0) return;
    constexpr int lanes = (dim == 64) ? 8 : 16;
    constexpr int pack = (dim % (lanes * 4) == 0) ? 4 : 2;
    constexpr int width = dim / lanes;
    constexpr int parallel = 32 / lanes;
    const int lane = threadIdx.x & 31;
    const int group = threadIdx.x >> 5;
    __shared__ double sh_acc[4][dim];
    __shared__ double sh_m[4];
    __shared__ double sh_l[4];
    const int total_tasks = cnt * DENSE_SPLITS;
    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const int ri = task / DENSE_SPLITS;
        const int ch = task - ri * DENSE_SPLITS;
        const int row = data.dense_rows[ri];
        const int jb = static_cast<int>((static_cast<long long>(particles) * ch) / DENSE_SPLITS);
        const int je = static_cast<int>((static_cast<long long>(particles) * (ch + 1)) / DENSE_SPLITS);
        double query[width];
        double acc[width];
        #pragma unroll
        for (int j = 0; j < width; ++j) {
            int f = pack * (lane % lanes + lanes * (j / pack)) + (j % pack);
            query[j] = (f < d) ? (__ldcs(q + static_cast<size_t>(row) * d + f) * (1.0 / FEATURE_SCALE)) : 0.0;
            acc[j] = 0.0;
        }
        double m = -INFINITY;
        double l = 0.0;
        for (int batch = jb + group * parallel; batch < je; batch += 4 * parallel) {
            int i = batch + lane / lanes;
            int col = (i < je) ? i : jb;
            int key[width];
            #pragma unroll
            for (int j = 0; j < width; j += pack) {
                const int32_t* src = p + static_cast<size_t>(col) * dim + pack * (lane % lanes) + lanes * j;
                if constexpr (pack == 4) {
                    int4 v = *reinterpret_cast<const int4*>(src);
                    key[j] = v.x; key[j + 1] = v.y; key[j + 2] = v.z; key[j + 3] = v.w;
                } else {
                    int2 v = *reinterpret_cast<const int2*>(src);
                    key[j] = v.x; key[j + 1] = v.y;
                }
            }
            double score = 0.0;
            #pragma unroll
            for (int j = 0; j < width; ++j) score += query[j] * static_cast<double>(key[j]);
            #pragma unroll
            for (int k = lanes / 2; k > 0; k >>= 1) score += __shfl_xor_sync(0xffffffffu, score, k);
            if (i < je) {
                if (score > m) {
                    double sf = (m == -INFINITY) ? 0.0 : exp(m - score);
                    l *= sf;
                    #pragma unroll
                    for (int j = 0; j < width; ++j) acc[j] *= sf;
                    m = score;
                }
                double w = exp(score - m);
                l += w;
                #pragma unroll
                for (int j = 0; j < width; ++j) acc[j] = fma(w, static_cast<double>(key[j]), acc[j]);
            }
        }
        double m_w = m;
        #pragma unroll
        for (int step = lanes; step < 32; step <<= 1) {
            m_w = fmax(m_w, __shfl_xor_sync(0xffffffffu, m_w, step));
        }
        double sf_w = (m == -INFINITY) ? 0.0 : exp(m - m_w);
        double l_w = l * sf_w;
        #pragma unroll
        for (int step = lanes; step < 32; step <<= 1) {
            l_w += __shfl_xor_sync(0xffffffffu, l_w, step);
        }
        #pragma unroll
        for (int j = 0; j < width; ++j) {
            double v = acc[j] * sf_w;
            #pragma unroll
            for (int step = lanes; step < 32; step <<= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, step);
            }
            if (lane < lanes) {
                int f = pack * (lane + lanes * (j / pack)) + (j % pack);
                sh_acc[group][f] = v;
            }
        }
        if (lane == 0) {
            sh_m[group] = m_w;
            sh_l[group] = l_w;
        }
        __syncthreads();
        if (group == 0) {
            double m_ch = fmax(fmax(sh_m[0], sh_m[1]), fmax(sh_m[2], sh_m[3]));
            double s0 = (sh_m[0] == -INFINITY) ? 0.0 : exp(sh_m[0] - m_ch);
            double s1 = (sh_m[1] == -INFINITY) ? 0.0 : exp(sh_m[1] - m_ch);
            double s2 = (sh_m[2] == -INFINITY) ? 0.0 : exp(sh_m[2] - m_ch);
            double s3 = (sh_m[3] == -INFINITY) ? 0.0 : exp(sh_m[3] - m_ch);
            double* dst = data.dense_part + (static_cast<size_t>(ri) * DENSE_SPLITS + ch) * (dim + 2);
            if (lane == 0) {
                dst[0] = m_ch;
                dst[1] = sh_l[0] * s0 + sh_l[1] * s1 + sh_l[2] * s2 + sh_l[3] * s3;
            }
            for (int f = lane; f < dim; f += 32) {
                dst[2 + f] = sh_acc[0][f] * s0 + sh_acc[1][f] * s1 + sh_acc[2][f] * s2 + sh_acc[3][f] * s3;
            }
        }
        __syncthreads();
    }
}

template <int dim>
__global__ __launch_bounds__(128, 4)
void refine_dense_stage2_kernel(
    double* __restrict__ energy,
    PairData data,
    int d,
    int* __restrict__ invalid) {
    const int cnt = min(*data.dense_cnt, DENSE_ROW_CAP);
    if (blockIdx.x >= cnt) return;
    const int ri = blockIdx.x;
    const int row = data.dense_rows[ri];
    const int stride = dim + 2;
    const double* base = data.dense_part + static_cast<size_t>(ri) * DENSE_SPLITS * stride;
    __shared__ double sh_sc[DENSE_SPLITS];
    __shared__ double sh_total;
    __shared__ double sh_red[4];
    if (threadIdx.x == 0) {
        double M = -INFINITY;
        for (int ch = 0; ch < DENSE_SPLITS; ++ch) M = fmax(M, base[ch * stride]);
        double tot = 0.0;
        for (int ch = 0; ch < DENSE_SPLITS; ++ch) {
            double mc = base[ch * stride];
            double sc = (mc == -INFINITY) ? 0.0 : exp(mc - M);
            sh_sc[ch] = sc;
            tot += base[ch * stride + 1] * sc;
        }
        sh_total = tot;
    }
    __syncthreads();
    double lnorm = 0.0;
    for (int f = threadIdx.x; f < d; f += blockDim.x) {
        double v = 0.0;
        for (int ch = 0; ch < DENSE_SPLITS; ++ch) {
            v += base[ch * stride + 2 + f] * sh_sc[ch];
        }
        v *= (1.0 / FEATURE_SCALE);
        lnorm += v * v;
    }
    lnorm = warp_sum_d(lnorm);
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) sh_red[wid] = lnorm;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < 4) ? sh_red[lane] : 0.0;
        v = warp_sum_d(v);
        if (lane == 0) {
            double total = sh_total;
            double value = (total > 0.0) ? (v / (total * total)) : 0.0;
            if (!(total > 0.0 && value > 3.0 && value <= 256.0 && isfinite(value))) {
                atomicExch(invalid, 1);
                return;
            }
            energy[row] = value;
            if (data.deposits) {
                int64_t pos = data.coords[2 * static_cast<size_t>(row)] * data.width +
                              data.coords[2 * static_cast<size_t>(row) + 1];
                atomicAdd(data.deposits + pos, value);
            }
        }
    }
}

__global__ void check_background_kernel(
    const uint8_t* __restrict__ packed_grid,
    const int64_t* __restrict__ coords,
    int count,
    int h,
    int w,
    size_t trip_cells,
    bool use_triplets,
    int* __restrict__ invalid) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= count) return;
    int lane = threadIdx.x & 31;
    float value = 0.0f;
    if (lane < 30) {
        int y = static_cast<int>(coords[2 * static_cast<size_t>(i)]) + lane / 6 - 2;
        int x = static_cast<int>(coords[2 * static_cast<size_t>(i) + 1]) + lane % 6 - 2;
        if (y < 0) y += h; else if (y >= h) y -= h;
        if (x < 0) x += w; else if (x >= w) x -= w;
        size_t cell = static_cast<size_t>(y) * w + x;
        value = static_cast<float>(sf::read_packed_grid(packed_grid, cell, trip_cells, use_triplets));
    }
    #pragma unroll
    for (int k = 16; k > 0; k >>= 1) value += __shfl_down_sync(0xffffffffu, value, k);
    if (lane == 0 && value < -0.82f * 30.0f) atomicExch(invalid, 1);
}

struct FlashTcState {
    bool init = false;
    cudaEvent_t ev_p_up = nullptr;
    cudaEvent_t ev_p_slot[P_SLOTS]{};
    cudaEvent_t ev_prefix_ready = nullptr;
    cudaEvent_t ev_prefix_done = nullptr;
    cudaEvent_t ev_energy_ready = nullptr;

    int32_t* h_p_base = nullptr;
    size_t h_p_bytes = 0;
    bool h_p_mmap = false;
    int32_t* h_p_slot[P_SLOTS]{};
    size_t h_p_slot_cap = 0;
    int* d_invalid = nullptr;
    int* h_invalid = nullptr;

    int32_t* d_p_i32 = nullptr;
    size_t d_p_i32_cap = 0;
    double* d_p_exp = nullptr;
    size_t d_p_exp_cap = 0;
    double* d_q = nullptr;
    size_t d_q_cap = 0;
    int32_t* d_values = nullptr;
    size_t d_values_cap = 0;
    uint4* d_query = nullptr;
    size_t d_query_cap = 0;
    uint4* d_key = nullptr;
    size_t d_key_cap = 0;
    float* d_bias = nullptr;
    size_t d_bias_cap = 0;
    float* d_mass = nullptr;
    size_t d_mass_cap = 0;
    float* d_tail = nullptr;
    size_t d_tail_cap = 0;
    unsigned* d_bitmap = nullptr;
    size_t d_bitmap_cap = 0;
    float* d_norms = nullptr;
    size_t d_norms_cap = 0;
    float* d_secondary = nullptr;
    size_t d_secondary_cap = 0;
    float2* d_extra_stats = nullptr;
    size_t d_extra_stats_cap = 0;
    unsigned* d_directions = nullptr;
    size_t d_directions_cap = 0;
    unsigned* d_dir_hist = nullptr;
    int* d_dense_rows = nullptr;
    int* d_dense_cnt = nullptr;
    double* d_dense_part = nullptr;

    template <typename T>
    static bool ensure_dev(T*& ptr, size_t& cap, size_t need) {
        if (need <= cap) return true;
        size_t ncap = std::max(need, cap + cap / 2);
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        cap = 0;
        if (cudaMalloc(&ptr, ncap * sizeof(T)) != cudaSuccess) return false;
        cap = ncap;
        return true;
    }

    int initialize() {
        if (init) return 0;
        if (cudaEventCreateWithFlags(&ev_p_up, cudaEventDisableTiming) != cudaSuccess) return -1;
        if (cudaEventCreateWithFlags(&ev_prefix_ready, cudaEventDisableTiming) != cudaSuccess) return -1;
        if (cudaEventCreateWithFlags(&ev_prefix_done, cudaEventDisableTiming) != cudaSuccess) return -1;
        if (cudaEventCreateWithFlags(&ev_energy_ready, cudaEventDisableTiming) != cudaSuccess) return -1;
        for (int i = 0; i < P_SLOTS; ++i) {
            if (cudaEventCreateWithFlags(&ev_p_slot[i], cudaEventDisableTiming) != cudaSuccess) return -1;
        }
        if (cudaMalloc(&d_invalid, sizeof(int)) != cudaSuccess) return -1;
        if (cudaHostAlloc(&h_invalid, sizeof(int), cudaHostAllocDefault) != cudaSuccess) return -1;
        if (cudaMalloc(&d_dir_hist, 2 * DIR_BINS * sizeof(unsigned)) != cudaSuccess) return -1;
        if (cudaMalloc(&d_dense_rows, DENSE_ROW_CAP * sizeof(int)) != cudaSuccess) return -1;
        if (cudaMalloc(&d_dense_cnt, sizeof(int)) != cudaSuccess) return -1;
        if (cudaMalloc(&d_dense_part, static_cast<size_t>(DENSE_ROW_CAP) * DENSE_SPLITS * 130 * sizeof(double)) != cudaSuccess) return -1;
        auto cfg_max_smem = [](const void* fn) {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        };
        cfg_max_smem(reinterpret_cast<const void*>(flash_tc_refine_kernel<64, 4, true>));
        cfg_max_smem(reinterpret_cast<const void*>(flash_tc_refine_kernel<96, 8, true>));
        cfg_max_smem(reinterpret_cast<const void*>(flash_tc_refine_kernel<128, 4, true>));
        *h_invalid = 0;
        init = true;
        return 0;
    }

    bool ensure_workspace(int N, int D, int n_pad, int dim) {
        size_t slice_words = static_cast<size_t>(feature_rows(D)) * D;
        if (slice_words > h_p_slot_cap) {
            if (h_p_base) {
                lf_free_dma_pinned(h_p_base, h_p_bytes, h_p_mmap);
                h_p_base = nullptr;
                h_p_bytes = 0;
            }
            for (int i = 0; i < P_SLOTS; ++i) h_p_slot[i] = nullptr;
            size_t slot_bytes = ((slice_words * sizeof(int32_t) + 4095) / 4096) * 4096;
            size_t total_bytes = slot_bytes * P_SLOTS;
            uint8_t* raw = static_cast<uint8_t*>(lf_alloc_dma_pinned(total_bytes, h_p_mmap));
            if (!raw) {
                h_p_slot_cap = 0;
                return false;
            }
            h_p_base = reinterpret_cast<int32_t*>(raw);
            h_p_bytes = total_bytes;
            for (int i = 0; i < P_SLOTS; ++i) {
                h_p_slot[i] = reinterpret_cast<int32_t*>(raw + static_cast<size_t>(i) * slot_bytes);
            }
            h_p_slot_cap = slice_words;
        }
        size_t p_elems = static_cast<size_t>(n_pad) * D;
        size_t v_elems = static_cast<size_t>(n_pad) * dim;
        size_t qk_u4 = static_cast<size_t>(n_pad) * (dim / 8) * 2;
        size_t bm_u32 = static_cast<size_t>(n_pad) * (n_pad / 32);
        return ensure_dev(d_p_i32, d_p_i32_cap, static_cast<size_t>(N) * D) &&
               ensure_dev(d_p_exp, d_p_exp_cap, p_elems) &&
               ensure_dev(d_q, d_q_cap, p_elems) &&
               ensure_dev(d_values, d_values_cap, v_elems) &&
               ensure_dev(d_query, d_query_cap, qk_u4) &&
               ensure_dev(d_key, d_key_cap, qk_u4) &&
               ensure_dev(d_bias, d_bias_cap, static_cast<size_t>(n_pad)) &&
               ensure_dev(d_mass, d_mass_cap, static_cast<size_t>(n_pad)) &&
               ensure_dev(d_tail, d_tail_cap, v_elems) &&
               ensure_dev(d_bitmap, d_bitmap_cap, bm_u32) &&
               ensure_dev(d_norms, d_norms_cap, static_cast<size_t>(n_pad)) &&
               ensure_dev(d_secondary, d_secondary_cap, v_elems) &&
               ensure_dev(d_extra_stats, d_extra_stats_cap, static_cast<size_t>(n_pad)) &&
               ensure_dev(d_directions, d_directions_cap, static_cast<size_t>(n_pad));
    }

    PairData make_pair_data(int prefix, bool concentrated, const int64_t* coords, double* deposits, int width, bool one_slice = false, int D = 128, int steps = 1) const {
        PairData data{};
        data.concentrated = concentrated;
        data.one_slice = one_slice;
        data.norms = d_norms;
        data.secondary = d_secondary;
        data.extra_stats = d_extra_stats;
        data.directions = d_directions;
        data.dir_hist = d_dir_hist;
        data.tiles_per_block = 0;
        data.prefix = prefix;
        data.query = d_query;
        data.key = d_key;
        data.bias = d_bias;
        data.values = d_values;
        data.coords = coords;
        data.deposits = deposits;
        data.width = width;
        data.tail = d_tail;
        data.mass = d_mass;
        data.bitmap = d_bitmap;
        data.dense_rows = d_dense_rows;
        data.dense_cnt = d_dense_cnt;
        data.dense_part = d_dense_part;
        const bool loose_diff = (D <= 64 && steps >= 64);
        data.marg_min = loose_diff ? 9.25f : 11.2f;
        data.marg_shift = loose_diff ? 1.8f : 0.35f;
        data.rep_base = 10.25f;
        return data;
    }

    bool upload_and_prepare(
        cublasHandle_t cublas,
        cudaStream_t s_up,
        cudaStream_t s_comp,
        cudaStream_t s_dn,
        sf::UploadPacker* feat_packer,
        const double* host_p,
        const double* host_m,
        const int64_t* host_coords,
        double* d_m,
        int64_t* d_coords,
        PairData& data,
        int N,
        int D,
        int n_pad,
        int dim,
        float spread,
        bool skip_mc_copy = false) {
        const size_t slice_rows = static_cast<size_t>(feature_rows(D));
        const int tiles = n_pad / 128;
        const int half_pref = (data.prefix / 2 / static_cast<int>(slice_rows)) * static_cast<int>(slice_rows);
        const int rows_per_proj = data.prefix ? (half_pref > 0 ? half_pref : 1024)
                                              : ((N <= 3072) ? ((tiles + 1) / 2) * 128 : ((tiles + 3) / 4) * 128);
        const double scale = 1.0 / std::sqrt(static_cast<double>(D));
        const double zero = 0.0;
        cudaStream_t prev_cublas_stream = nullptr;
        cublasGetStream(cublas, &prev_cublas_stream);
        struct StreamGuard {
            cublasHandle_t h;
            cudaStream_t s;
            ~StreamGuard() { if (s) cublasSetStream(h, s); }
        } guard{cublas, prev_cublas_stream};

        if (cudaMemsetAsync(d_invalid, 0, sizeof(int), s_comp) != cudaSuccess) return false;
        if (cudaMemsetAsync(d_dense_cnt, 0, sizeof(int), s_comp) != cudaSuccess) return false;
        if (cudaMemsetAsync(d_dir_hist, 0, 2 * DIR_BINS * sizeof(unsigned), s_comp) != cudaSuccess) return false;
        if (!skip_mc_copy) {
            if (cudaMemcpyAsync(d_m, host_m, static_cast<size_t>(D) * D * sizeof(double), cudaMemcpyHostToDevice, s_comp) != cudaSuccess) return false;
            if (cudaMemcpyAsync(d_coords, host_coords, static_cast<size_t>(N) * 2 * sizeof(int64_t), cudaMemcpyHostToDevice, s_up) != cudaSuccess) return false;
        }

        int projected = 0;
        size_t slot_idx = 0;
        for (int first = 0; first < N; first += static_cast<int>(slice_rows)) {
            int end = std::min(N, first + static_cast<int>(slice_rows));
            size_t words = static_cast<size_t>(end - first) * D;
            size_t off = static_cast<size_t>(first) * D;
            int slot = static_cast<int>(slot_idx % P_SLOTS);
            if (feat_packer) {
                if (!feat_packer->wait_chunk(slot_idx, ev_p_slot)) return false;
            } else {
                if (slot_idx >= static_cast<size_t>(P_SLOTS)) {
                    if (cudaEventSynchronize(ev_p_slot[slot]) != cudaSuccess) return false;
                }
                if (!host_pack_features_i32(host_p + off, h_p_slot[slot], words, true, static_cast<size_t>(N) * D - off)) {
                    return false;
                }
            }
            if (cudaMemcpyAsync(d_p_i32 + off, h_p_slot[slot], words * sizeof(int32_t),
                                cudaMemcpyHostToDevice, s_up) != cudaSuccess) return false;
            if (cudaEventRecord(ev_p_slot[slot], s_up) != cudaSuccess) return false;
            if (feat_packer) feat_packer->poll_release(slot_idx, ev_p_slot);
            ++slot_idx;

            bool last = (end == N);
            if (!last && end != data.prefix && end - projected < rows_per_proj) continue;
            if (cudaEventRecord(ev_p_up, s_up) != cudaSuccess) return false;
            if (cudaStreamWaitEvent(s_comp, ev_p_up, 0) != cudaSuccess) return false;
            int count = end - projected;
            expand_norms_kernel<<<(count + 7) / 8, 256, 0, s_comp>>>(
                d_p_i32, d_p_exp, d_norms, d_directions, projected, count, D);
            if (last && N < n_pad) {
                if (cudaMemsetAsync(d_p_exp + static_cast<size_t>(N) * D, 0,
                                    static_cast<size_t>(n_pad - N) * D * sizeof(double), s_comp) != cudaSuccess) return false;
                count += n_pad - N;
            }
            cublasSetStream(cublas, s_comp);
            if (cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, D, count, D,
                            &scale, d_m, D, d_p_exp + static_cast<size_t>(projected) * D, D,
                            &zero, d_q + static_cast<size_t>(projected) * D, D) != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
            auto launch_prep = [&](auto w_tag) {
                constexpr int DIM = decltype(w_tag)::value;
                prepare_flash_pairs_kernel<DIM><<<count / 8, 256, 0, s_comp>>>(
                    d_p_i32, d_q, data, N, D, spread, d_invalid, projected);
                if (end == data.prefix) {
                    cudaEventRecord(ev_prefix_ready, s_comp);
                    cudaStreamWaitEvent(s_dn, ev_prefix_ready, 0);
                    launch_first_square<DIM>(s_dn, data, N, n_pad, d_invalid);
                    cudaEventRecord(ev_prefix_done, s_dn);
                }
            };
            if (dim == 64) launch_prep(std::integral_constant<int, 64>{});
            else if (dim == 96) launch_prep(std::integral_constant<int, 96>{});
            else launch_prep(std::integral_constant<int, 128>{});
            projected = end;
        }
        return true;
    }

    void launch_stream(cudaStream_t s_comp, PairData& data, int N, int n_pad, int dim) {
        float gap = 23.0f + 0.5f * log2f(static_cast<float>(n_pad) / 8192.0f);
        data.tiles_per_block = 0;
        if (data.prefix > 0) {
            cudaStreamWaitEvent(s_comp, ev_prefix_done, 0);
        }
        auto run = [&](auto w_tag) {
            constexpr int DIM = decltype(w_tag)::value;
            if (data.prefix > 0) {
                if constexpr (DIM <= 96) {
                    if ((n_pad / 128) < V100_SMS && (n_pad / 128) >= 48 &&
                        (data.prefix & 127) == 0 && data.prefix < n_pad &&
                        std::getenv("LF_NO_BAL_P2") == nullptr) {
                        const int n_rows = n_pad - data.prefix;
                        const size_t sec_n = static_cast<size_t>(n_rows) * DIM;
                        const int iblks = std::max((n_rows + 255) / 256,
                                                   std::min(256, std::max(1, static_cast<int>((sec_n + 255) / 256))));
                        init_bal_p2_kernel<<<iblks, 256, 0, s_comp>>>(data.extra_stats, data.secondary, data.prefix, n_pad, DIM);
                        if (N == n_pad) square_pairs_bal_kernel<DIM, false><<<V100_SMS, 256, 0, s_comp>>>(data, N, n_pad, gap, d_invalid);
                        else square_pairs_bal_kernel<DIM, true><<<V100_SMS, 256, 0, s_comp>>>(data, N, n_pad, gap, d_invalid);
                        return;
                    }
                }
                if (N == n_pad) square_pairs_kernel<DIM, false, false, false><<<n_pad / 128, 256, 0, s_comp>>>(data, N, n_pad, gap, d_invalid);
                else square_pairs_kernel<DIM, true, false, false><<<n_pad / 128, 256, 0, s_comp>>>(data, N, n_pad, gap, d_invalid);
            } else if (n_pad > V100_SMS * 128 && DIM > 64) {
                int tiles = n_pad / 32;
                int all = tiles * (n_pad / 128);
                data.tiles_per_block = (all + V100_SMS - 1) / V100_SMS;
                int blocks = (all + data.tiles_per_block - 1) / data.tiles_per_block;
                if (N == n_pad) stream_pairs_kernel<DIM, 8, false, true, true, false, false><<<blocks, 256, 0, s_comp>>>(data, N, n_pad, gap, d_invalid);
                else stream_pairs_kernel<DIM, 8, true, true, true, false, false><<<blocks, 256, 0, s_comp>>>(data, N, n_pad, gap, d_invalid);
            } else {
                auto go = [&](auto g_tag, auto p_tag) {
                    constexpr int G = decltype(g_tag)::value;
                    constexpr bool PF = decltype(p_tag)::value;
                    int blocks = n_pad / (G * 16);
                    if (N == n_pad) stream_pairs_kernel<DIM, G, false, PF, false, false, false><<<blocks, 32 * G, 0, s_comp>>>(data, N, n_pad, gap, d_invalid);
                    else stream_pairs_kernel<DIM, G, true, PF, false, false, false><<<blocks, 32 * G, 0, s_comp>>>(data, N, n_pad, gap, d_invalid);
                };
                if (n_pad > V100_SMS * 128 && n_pad <= V100_SMS * 192) go(std::integral_constant<int, 4>{}, std::false_type{});
                else if (n_pad <= 2560 && DIM == 64) go(std::integral_constant<int, 2>{}, std::true_type{});
                else if (DIM == 96 || n_pad <= V100_SMS * 64) go(std::integral_constant<int, 4>{}, std::true_type{});
                else go(std::integral_constant<int, 8>{}, std::true_type{});
            }
        };
        if (dim == 64) run(std::integral_constant<int, 64>{});
        else if (dim == 96) run(std::integral_constant<int, 96>{});
        else run(std::integral_constant<int, 128>{});
    }

    void launch_refine(cudaStream_t s_comp, PairData& data, double* d_energy, int N, int D, int n_pad, int dim) {
        const bool coop_dense = (std::getenv("LF_NO_COOP_DENSE") == nullptr) &&
                                (dim == 128) && (N >= 6144) &&
                                (data.dense_rows != nullptr);
        PairData rdata = data;
        if (!coop_dense) rdata.dense_rows = nullptr;
        auto go = [&](auto w_tag) {
            constexpr int DIM = decltype(w_tag)::value;
            if constexpr (DIM == 96) {
                flash_tc_refine_kernel<DIM, 8, true><<<N, 256, 0, s_comp>>>(
                    rdata.values, d_q, d_energy, rdata, n_pad, D, N, d_invalid);
            } else {
                flash_tc_refine_kernel<DIM, 4, true><<<N, 128, 0, s_comp>>>(
                    rdata.values, d_q, d_energy, rdata, n_pad, D, N, d_invalid);
            }
            if constexpr (DIM == 128) {
                if (coop_dense) {
                    refine_dense_stage1_kernel<DIM><<<V100_SMS, 128, 0, s_comp>>>(
                        rdata.values, d_q, rdata, D, N);
                    refine_dense_stage2_kernel<DIM><<<DENSE_ROW_CAP, 128, 0, s_comp>>>(
                        d_energy, rdata, D, d_invalid);
                }
            }
        };
        if (dim == 64) go(std::integral_constant<int, 64>{});
        else if (dim == 96) go(std::integral_constant<int, 96>{});
        else go(std::integral_constant<int, 128>{});
    }
};

} // namespace ftc
