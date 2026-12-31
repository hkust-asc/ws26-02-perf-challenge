#pragma once

constexpr float log2e = 1.4426950408889634f;
constexpr double inv_fixed = 0x1p-28;

__global__ void sort_keys(const int* p, int* sorted, int* order, int n, int d, int dim, int padded,
                          int* guard, int shift, float* moment, const double* gram) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (r >= padded) return;
    __shared__ float norm[32], gram2[32];
    int w = threadIdx.x / 32;
    // Trace(G) is the total squared feature norm. Squaring all entries
    // of G=P^T P detects repeated directions even in alternating rows.
    float v = 0.f, gram_sum = 0.f;
    if (r < n) {
        for (int j = lane; j < d; j += 32) {
            float x = float(p[r * d + j]);
            v = fmaf(x, x, v);
        }
    }
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < d * d; j += gridDim.x * blockDim.x) {
        float a = float(gram[j]);
        gram_sum = fmaf(a, a, gram_sum);
    }
    for (int dx = 16; dx; dx >>= 1) {
        v += __shfl_xor_sync(full, v, dx);
        gram_sum += __shfl_xor_sync(full, gram_sum, dx);
    }
    if (!lane) {
        norm[w] = v;
        gram2[w] = gram_sum;
        if (r < n && (v > 3.99f * d * 0x1p56f || v < .08f * d * 0x1p56f)) atomicExch(guard, 1);
    }
    __syncthreads();
    if (!w) {
        float sum = norm[lane] * 0x1p-56f;
        float bias = gram2[lane];
        for (int delta = 16; delta; delta >>= 1) {
            sum += __shfl_xor_sync(full, sum, delta);
            bias += __shfl_xor_sync(full, bias, delta);
        }
        if (!lane) {
            atomicAdd(moment, sum);
            atomicAdd(moment + 1, bias);
        }
    }
    int pos = r;
    // Interleave the best keys of each complete group first. The last
    // partial group stays in place, so padding is always at the end.
    if (r / 32 < n / 32) {
        int better = norm[lane] > v || (norm[lane] == v && lane < w);
        int rank = __popc(__ballot_sync(full, better));
        pos = rank * (n / 32) + r / 32;
    }
    if (!lane) order[r] = pos + shift;
    if (r < n)
        for (int j = lane; j < dim; j += 32) sorted[pos * dim + j] = j < d ? p[r * d + j] : 0;
}

__global__ void unpack_p(const int* p, double* values, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) values[i] = p[i] * inv_fixed;
}

__device__ __forceinline__ unsigned half_pair(float a, float b) {
    const __half2_raw h = __floats2half2_rn(a, b);
    return unsigned(h.x) | (unsigned(h.y) << 16);
}

// Compensate the leading rounding in both operands with a second product.
// h = round(x), r = x-h, z = x/8 + 8r. Then (h*h' + z*z')*(64/65)
// equals x*x' + 64*r*r' before rounding z. The second product is used
// only in the light portion of each weighted sum.
__device__ __forceinline__ void split_pair(float a, float b, unsigned& high, unsigned& aux) {
    high = half_pair(a, b);
    float2 v = __half22float2(__floats2half2_rn(a, b));
    aux = half_pair((a - v.x) * 8.f + a * .125f, (b - v.y) * 8.f + b * .125f);
}

__global__ void encode(const double* p, const double* q, uint4* keys, uint4* queries, float2* offsets,
                       const int* order, int n, int d, int dim, int padded, int start, const float* moment,
                       int count, float quantile, int* guard) {
    int r = start + (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= padded) return;
    int lane = threadIdx.x % 32;
    float norm = 0;
    const int plane = padded * (dim / 8);
    if (lane < dim / 8) {
        unsigned h0[4], h1[4], k0[4], k1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int f = 8 * lane + 2 * i;
            int pos = r * d + f;
            float a = (r < n && f < d) ? float(p[pos]) : 0;
            float b = (r < n && f + 1 < d) ? float(p[pos + 1]) : 0;
            float x = (r < n && f < d) ? float(q[pos]) : 0;
            float y = (r < n && f + 1 < d) ? float(q[pos + 1]) : 0;
            norm += x * x + y * y;
            split_pair(a, b, k0[i], k1[i]);
            split_pair(x * (64.f / 65.f), y * (64.f / 65.f), h0[i], h1[i]);
        }
        int v = r * (dim / 8) + lane;
        int key = order[r];
        int kv = (key / 32) * 32 * (dim / 8) + lane * 32 + ((key & 31) ^ ((key >> 1) & 4));
        keys[kv] = uint4{k0[0], k0[1], k0[2], k0[3]};
        keys[kv + plane] = uint4{k1[0], k1[1], k1[2], k1[3]};
        queries[v] = uint4{h0[0], h0[1], h0[2], h0[3]};
        queries[v + plane] = uint4{h1[0], h1[1], h1[2], h1[3]};
    }
#pragma unroll
    for (int delta = 8; delta; delta >>= 1) norm += __shfl_xor_sync(full, norm, delta);
    if (!lane) {
        float sigma = sqrtf(norm * (*moment / count));
        // A panel of isotropic features has normalized squared Gram norm
        // near 1/d + 1/rows. The factor here is an empirical safety check.
        float bias = moment[1];
        if (!(sigma < 17.f) || bias > (1.5f / d + 1.5f * d / count) * moment[0] * moment[0])
            atomicExch(guard, 1);
        offsets[r] = make_float2(fmaxf(0.f, 3.8f * sigma - 13.f), quantile * sigma);
    }
}

struct Frag {
    float x[8];
    __device__ __forceinline__ void score(unsigned a, unsigned b, unsigned c, unsigned d) {
        asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
                     : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]),
                       "+f"(x[7])
                     : "r"(a), "r"(b), "r"(c), "r"(d));
    }
    __device__ __forceinline__ void pool(unsigned a, unsigned b, unsigned c, unsigned d) {
        asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
                     : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]), "+f"(x[4]), "+f"(x[5]), "+f"(x[6]),
                       "+f"(x[7])
                     : "r"(a), "r"(b), "r"(c), "r"(d));
    }
};

__device__ __forceinline__ uint2 reorder(unsigned pair0, unsigned pair2, int lane) {
    unsigned local = lane & 2 ? pair2 : pair0;
    unsigned other = __shfl_xor_sync(full, lane & 2 ? pair0 : pair2, 2);
    return lane & 2 ? make_uint2(other, local) : make_uint2(local, other);
}

__device__ __forceinline__ int swizzle(int row) {
    return row ^ ((row >> 1) & 4);
}

template <int D, int Warps, int partitions>
__global__ void screen(const uint4* __restrict__ query, const uint4* __restrict__ keys,
                       const float2* __restrict__ offsets, unsigned* __restrict__ masks,
                       float* __restrict__ num, float2* __restrict__ stats, int n, int padded, float margin,
                       int mid, bool initial) {
    constexpr int chunks = D / 8;
    __shared__ uint4 buffers[2][2][chunks][32];
    __shared__ uint4 extra[Warps][chunks][16];
    int lane = threadIdx.x % 32;
    int w = threadIdx.x / 32;
    // Volta m8n8k4 uses four groups per warp. Lane bits 3 and 2
    // select the row and column octets of the 16-by-16 score tile.
    int quad = (lane & 3) + (lane >> 4) * 4;
    int group = lane & 4;
    // First launch covers the upper left square. The next launch packs the
    // two remaining rectangles into one grid to avoid a short final wave.
    // Split initial key panels to expose more independent warps per SM.
    int plane = int(blockIdx.x) % partitions;
    int origin = int(blockIdx.x) / partitions * Warps * 16;
    bool right = !initial && origin >= padded - mid;
    if (!initial) origin += right ? mid - padded : mid;
    int row = origin + w * 16 + (lane & 8);
    int q = row + quad;
    int r = row + (quad & 5);
    int stride = padded * chunks;
    uint4 hi[chunks];
#pragma unroll
    for (int j = 0; j < chunks; ++j) {
        hi[j] = query[q * chunks + j];
        if (!(lane & 4)) extra[w][j][(lane & 8) + quad] = query[stride + q * chunks + j];
    }
    float2 a0 = offsets[r], a1 = offsets[r + 2];
    float shift[2] = {a0.x, a1.x};
    float lower[2] = {a0.y, a1.y};
    if (right && origin < mid) {
#pragma unroll
        for (int k = 0; k < partitions; ++k) {
            lower[0] = fmaxf(lower[0], stats[k * padded + r].x);
            lower[1] = fmaxf(lower[1], stats[k * padded + r + 2].x);
        }
    }
    float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float mass[2] = {0, 0};
    Frag vectors[D / 16] = {};
    int first = right ? mid / 32 : 0;
    int last = right ? padded / 32 : mid / 32;
    int keylane = group * 2 + quad;
    auto load = [&](int b) {
#pragma unroll
        for (int k = threadIdx.x; k < 32 * chunks; k += Warps * 32) {
            int idx = b * 32 * chunks + k;
            buffers[0][0][k / 32][k % 32] = keys[idx];
            buffers[0][1][k / 32][k % 32] = keys[idx + stride];
        }
    };
    first += plane;
    load(first);
    for (int b = first; b < last; b += partitions) {
        int shift_idx = ((b - first) / partitions) & 1;
        const auto& tile = buffers[shift_idx];
        __syncthreads();
        // Hide the next pair of key panels behind independent matrix
        // operations. Keep values in registers until the queue advances.
        constexpr int segments = chunks / Warps;
        uint4 front[segments], back[segments];
        if (b + partitions < last) {
#pragma unroll
            for (int j = 0; j < segments; ++j) {
                int idx = (b + partitions) * 32 * chunks + j * Warps * 32 + threadIdx.x;
                front[j] = keys[idx];
                back[j] = keys[idx + stride];
            }
        }
        Frag scores[2] = {};
#pragma unroll
        for (int j = 0; j < chunks; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint4 a = hi[j], c = tile[0][j][swizzle(i * 16 + keylane)];
                scores[i].score(a.x, a.y, c.x, c.y);
                scores[i].score(a.z, a.w, c.z, c.w);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint4 a = extra[w][j][(lane & 8) + quad], c = tile[1][j][swizzle(i * 16 + keylane)];
                scores[i].score(a.x, a.y, c.x, c.y);
                scores[i].score(a.z, a.w, c.z, c.w);
            }
        }
        if (b + partitions < last) {
#pragma unroll
            for (int j = 0; j < segments; ++j) {
                int v = j * Warps + w;
                buffers[shift_idx ^ 1][0][v][lane] = front[j];
                buffers[shift_idx ^ 1][1][v][lane] = back[j];
            }
        }
        if (b * 32 + 32 > n) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    if (32 * b + 16 * i + group * 2 + (lane & 2) + (k & 5) >= n)
                        scores[i].x[k] = -CUDART_INF_F;
            }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float peak = maximum[u];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int c = (k & 1) + (k & 2) * 2;
                    float v = scores[i].x[2 * u + c];
                    peak = fmaxf(v, peak);
                }
            }
            peak = fmaxf(peak, __shfl_xor_sync(full, peak, 2));
            peak = fmaxf(peak, __shfl_xor_sync(full, peak, 4));
            maximum[u] = peak;
            // Beyond ten natural-log units above the shift, the weight
            // could approach the binary16 overflow range. Refine it too.
            float cut = fminf(fmaxf(peak, lower[u]) - margin, shift[u] + 10.f);
            unsigned mask = 0;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int c = (k & 1) + (k & 2) * 2;
                    float& v = scores[i].x[2 * u + c];
                    bool selected = v > cut;
                    mask |= unsigned(selected) << (16 * i + c);
                    v = selected ? 0.f : pow2_fast((v - shift[u]) * log2e);
                    mass[u] += v;
                }
            }
            mask <<= (lane & 2) + group * 2;
            mask |= __shfl_xor_sync(full, mask, 2);
            mask |= __shfl_xor_sync(full, mask, 4);
            if (!(lane & 6)) masks[(r + u * 2) * (padded / 32) + b] = mask;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                float* x = scores[i].x + 4 * part;
                uint2 my = reorder(half_pair(x[0], x[1]), half_pair(x[2], x[3]), lane);
                uint2 peer = make_uint2(__shfl_xor_sync(full, my.x, 4), __shfl_xor_sync(full, my.y, 4));
#pragma unroll
                for (int j = 0; j < D / 16; ++j) {
                    int k = i * 16 + group * 2 + part * 4 + (lane & 3);
                    int f = 2 * j + (group >> 2);
                    uint2 a = reinterpret_cast<const uint2*>(&tile[0][f][swizzle(k)])[lane >> 4];
                    vectors[j].pool(my.x, my.y, a.x, a.y);
                }
#pragma unroll
                for (int j = 0; j < D / 16; ++j) {
                    int k = i * 16 + group * 2 + part * 4 + (lane & 3);
                    int f = 2 * j + (group >> 2);
                    uint2 p = reinterpret_cast<const uint2*>(&tile[0][f][swizzle(k ^ 8)])[lane >> 4];
                    vectors[j].pool(peer.x, peer.y, p.x, p.y);
                }
            }
        }
    }

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        int dest = ((right ? partitions : 0) + plane) * padded + r + 2 * u;
        float z = mass[u];
        z += __shfl_xor_sync(full, z, 2);
        z += __shfl_xor_sync(full, z, 4);
        if (!(lane & 6)) stats[dest] = make_float2(maximum[u], z);
#pragma unroll
        for (int j = 0; j < D / 16; ++j) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                int col = j * 16 + group * 2 + (lane & 2) + 4 * t;
                float* p = vectors[j].x + 2 * u + 4 * t;
                *reinterpret_cast<float2*>(num + dest * D + col) = make_float2(p[0], p[1]);
            }
        }
    }
}

template <int D, int partitions>
__global__ void combine(const unsigned* __restrict__ masks, const float2* __restrict__ stats,
                        const float2* __restrict__ offsets, const float* __restrict__ num,
                        const int* __restrict__ features, const double* __restrict__ query, double* energy,
                        int n, int d, int padded, int* guard) {
    constexpr int capacity = 3072, width = 16, threads = 128, groups = threads / width;
    constexpr int pack = D % 64 == 0 ? 4 : 2;
    constexpr int splits = 2 * partitions;
    __shared__ unsigned short list[capacity];
    __shared__ int count;
    __shared__ double vectors[groups][D], sums[groups];
    int i = blockIdx.x, t = threadIdx.x;
    if (!t) count = 0;
    const int words = padded / 32;
    __syncthreads();
    // Reserve a contiguous group of list entries with one atomic per warp.
    int rank = t % 32;
    for (int k = t; k - rank < words; k += threads) {
        unsigned mask = k < words ? __ldcs(masks + i * words + k) : 0u;
        int bits = __popc(mask);
        int end = bits;
#pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            int add = __shfl_up_sync(full, end, step);
            if (rank >= step) end += add;
        }
        int base = rank == 31 ? atomicAdd(&count, end) : 0;
        int pos = __shfl_sync(full, base, 31) + end - bits;
        while (mask && pos < capacity) {
            list[pos++] = 32 * k + __ffs(mask) - 1;
            mask &= mask - 1;
        }
    }
    __syncthreads();
    float peak = stats[i].x;
    float mass = stats[i].y;
    for (int j = 1; j < splits; ++j) {
        float2 p = stats[j * padded + i];
        peak = fmaxf(peak, p.x);
        mass += p.y;
    }
    int lane = t % width, group = t / width;
    // The initial threshold is a prediction only. A row whose true
    // peak falls short takes the complete dot-product path.
    const bool dense = count > capacity || peak < 7.f || peak < offsets[i].y;
    const int length = dense ? n : count;
    const unsigned live = ((1u << width) - 1u) << ((t % 32) / width * width);
    double coeff[D / width], u[D / width] = {}, total = 0.;
#pragma unroll
    for (int j = 0; j < D / width; ++j) {
        int x = (j / pack * width + lane) * pack + j % pack;
        coeff[j] = (x < d ? __ldcs(query + i * d + x) : 0.) * inv_fixed;
    }
    for (int k = group; k < length; k += groups) {
        int key = dense ? k : list[k];
        double score = 0.;
        double v[D / width];
#pragma unroll
        for (int j = 0; j < D / (pack * width); ++j) {
            if constexpr (pack == 4) {
                const int4 p = reinterpret_cast<const int4*>(features)[key * (D / 4) + j * width + lane];
                v[4 * j] = double(p.x);
                v[4 * j + 1] = double(p.y);
                v[4 * j + 2] = double(p.z);
                v[4 * j + 3] = double(p.w);
            } else {
                const int2 p = reinterpret_cast<const int2*>(features)[key * (D / 2) + j * width + lane];
                v[2 * j] = double(p.x);
                v[2 * j + 1] = double(p.y);
            }
        }
        double second = 0.;
#pragma unroll
        for (int j = 0; j < D / width; j += 2) {
            score = fma(v[j], coeff[j], score);
            second = fma(v[j + 1], coeff[j + 1], second);
        }
        score += second;
#pragma unroll
        for (int delta = width / 2; delta; delta >>= 1) score += __shfl_xor_sync(live, score, delta, width);
        double a = pow2_fast(float(score - double(peak)) * log2e);
        total += a;
#pragma unroll
        for (int j = 0; j < D / width; ++j) u[j] = fma(v[j], a, u[j]);
    }
#pragma unroll
    for (int j = 0; j < D / width; ++j) vectors[group][(j / pack * width + lane) * pack + j % pack] = u[j];
    if (!lane) sums[group] = total;
    __syncthreads();
    if (t < 32) {
        // The two sums were shifted by different logit offsets. Bring
        // the light part to the peak scale before combining both moments.
        double factor = dense ? 0. : exp(double(offsets[i].x) - double(peak));
        double den = warp_reduce<false>(t < groups ? sums[t] : 0.) + factor * mass;
        double norm = 0.;
#pragma unroll
        for (int j = 0; j < D / 32; ++j) {
            int f = 32 * j + t;
            double v = 0.;
#pragma unroll
            for (int g = 0; g < groups; ++g) v += vectors[g][f];
            float tail = __ldcs(num + i * D + f);
            for (int b = 1; b < splits; ++b) tail += __ldcs(num + (i + b * padded) * D + f);
            v = fma(factor, double(tail), v * inv_fixed);
            norm = fma(v, v, norm);
        }
        norm = warp_reduce<false>(norm);
        if (!t) {
            double e = norm / (den * den);
            if (!(e >= 0. && e <= 4.0 * d) || !(den > 0.)) atomicExch(guard, 1);
            energy[i] = e;
        }
    }
}
