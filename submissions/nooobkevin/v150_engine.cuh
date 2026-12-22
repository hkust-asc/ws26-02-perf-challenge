#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sched.h>
#include <vector>

extern "C" void lf_spin_warmup();
extern "C" void lf_cast_d2f_l3(const double* src, float* dst, long cells, int threads, int prefetch);
extern "C" void lf_cast_d2f_rows_l3(const double* src, float* dst, int rows, int width,
                                    int stride, int threads, int prefetch);
extern "C" void lf_cast_d2f_l3_nt(const double* src, float* dst, long cells, int threads, int prefetch);
extern "C" void lf_cast_d2f_rows_l3_nt(const double* src, float* dst, int rows, int width,
                                       int stride, int threads, int prefetch);
extern "C" int lf_pack_grid_i24(const double* src, unsigned char* dst, long cells,
                                int threads, int nt_store);

__global__ void unpack_i24_to_f32_band(
    const unsigned char* __restrict__ p24_base, float* __restrict__ a32_base,
    int first_row, int rows, int W, int stride) {
    const long cell_start = static_cast<long>(first_row) * W;
    const long total = static_cast<long>(rows) * W;
    const long cell_end = cell_start + total;
    const long aligned_start = (cell_start + 3L) & ~3L;
    const long aligned_end = cell_end & ~3L;
    const long n_quads = (aligned_end > aligned_start) ? ((aligned_end - aligned_start) >> 2) : 0;
    const long tid = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    constexpr float kInv = 1.0f / 4194304.0f;
    if (tid < n_quads) {
        const long c0 = aligned_start + (tid << 2);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(p24_base + c0 * 3L);
        const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
        const float f0 = static_cast<float>(static_cast<int32_t>(w0 << 8) >> 8) * kInv;
        const float f1 = static_cast<float>(static_cast<int32_t>(((w0 >> 24) | (w1 << 8)) << 8) >> 8) * kInv;
        const float f2 = static_cast<float>(static_cast<int32_t>(((w1 >> 16) | (w2 << 16)) << 8) >> 8) * kInv;
        const float f3 = static_cast<float>(static_cast<int32_t>(w2) >> 8) * kInv;
        if (W == stride) {
            if ((c0 & 3L) == 0) {
                *reinterpret_cast<float4*>(a32_base + c0) = make_float4(f0, f1, f2, f3);
            } else {
                a32_base[c0] = f0; a32_base[c0 + 1] = f1; a32_base[c0 + 2] = f2; a32_base[c0 + 3] = f3;
            }
        } else {
            const float vals[4] = {f0, f1, f2, f3};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const long idx = c0 + j;
                const int r = static_cast<int>(idx / W);
                const int col = static_cast<int>(idx - static_cast<long>(r) * W);
                a32_base[static_cast<long>(r) * stride + col] = vals[j];
            }
        }
    }
    if (tid == 0) {
        auto store_one = [&](long idx) {
            const unsigned char* p = p24_base + idx * 3L;
            uint32_t u = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
            float f = static_cast<float>(static_cast<int32_t>(u << 8) >> 8) * kInv;
            if (W == stride) a32_base[idx] = f;
            else {
                int r = static_cast<int>(idx / W);
                int col = static_cast<int>(idx - static_cast<long>(r) * W);
                a32_base[static_cast<long>(r) * stride + col] = f;
            }
        };
        for (long idx = cell_start; idx < aligned_start && idx < cell_end; ++idx) store_one(idx);
        for (long idx = (aligned_start > aligned_end ? aligned_start : aligned_end); idx < cell_end; ++idx) store_one(idx);
    }
}

// -------------------- Host Pinned Output Pool (pre-touched, 512 MB cap) --------------------
struct V150OutSlot {
    double* ptr = nullptr;
    size_t bytes = 0;
    uint32_t gen = 1;
    bool busy = false;
    uint64_t last_use = 0;
};

class V150OutPool {
public:
    static constexpr size_t kCapBytes = 512ULL * 1024 * 1024;

    uint64_t acquire(size_t bytes, double** out_ptr) {
        std::lock_guard<std::mutex> lk(mu_);
        ++tick_;
        int best = -1;
        uint64_t best_use = 0;
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            if (!slots_[i].busy && slots_[i].ptr && slots_[i].bytes == bytes) {
                if (best < 0 || slots_[i].last_use > best_use) {
                    best = i; best_use = slots_[i].last_use;
                }
            }
        }
        if (best >= 0) {
            slots_[best].busy = true;
            slots_[best].last_use = tick_;
            *out_ptr = slots_[best].ptr;
            return make_handle(best, slots_[best].gen);
        }
        while (used_bytes_ + bytes > kCapBytes) {
            int ev = -1;
            uint64_t old_use = UINT64_MAX;
            for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
                if (!slots_[i].busy && slots_[i].ptr && slots_[i].last_use < old_use) {
                    ev = i; old_use = slots_[i].last_use;
                }
            }
            if (ev < 0) break;
            cudaFreeHost(slots_[ev].ptr);
            used_bytes_ -= slots_[ev].bytes;
            slots_[ev].ptr = nullptr;
            slots_[ev].bytes = 0;
            slots_[ev].gen++;
        }
        double* p = nullptr;
        if (cudaMallocHost(reinterpret_cast<void**>(&p), bytes) != cudaSuccess) {
            cudaGetLastError();
            *out_ptr = nullptr;
            return 0;
        }
        char* cp = reinterpret_cast<char*>(p);
        for (size_t off = 0; off < bytes; off += 4096) cp[off] = 0;
        if (bytes > 0) cp[bytes - 1] = 0;
        int idx = -1;
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            if (!slots_[i].ptr) { idx = i; break; }
        }
        if (idx < 0) { idx = static_cast<int>(slots_.size()); slots_.emplace_back(); }
        slots_[idx].ptr = p;
        slots_[idx].bytes = bytes;
        slots_[idx].busy = true;
        slots_[idx].last_use = tick_;
        used_bytes_ += bytes;
        *out_ptr = p;
        return make_handle(idx, slots_[idx].gen);
    }

    void release(uint64_t handle) {
        if (!handle) return;
        const int idx = static_cast<int>(handle & 0xffffffffULL);
        const uint32_t gen = static_cast<uint32_t>(handle >> 32);
        std::lock_guard<std::mutex> lk(mu_);
        if (idx >= 0 && idx < static_cast<int>(slots_.size())
            && slots_[idx].gen == gen && slots_[idx].busy) {
            slots_[idx].busy = false;
            slots_[idx].last_use = ++tick_;
        }
    }

    ~V150OutPool() {
        for (auto& s : slots_) if (s.ptr) cudaFreeHost(s.ptr);
    }

private:
    static uint64_t make_handle(int idx, uint32_t gen) {
        return (static_cast<uint64_t>(gen) << 32) | static_cast<uint32_t>(idx);
    }
    std::mutex mu_;
    std::vector<V150OutSlot> slots_;
    size_t used_bytes_ = 0;
    uint64_t tick_ = 0;
};

static V150OutPool& v150_out_pool() {
    static V150OutPool pool;
    return pool;
}

extern "C" uint64_t lf_acquire_output(size_t bytes, double** out_ptr) {
    return v150_out_pool().acquire(bytes, out_ptr);
}

extern "C" void lf_release_output(uint64_t handle) {
    v150_out_pool().release(handle);
}

// -------------------- Volta PTX Helpers --------------------
__device__ __forceinline__ void v151_mma_rc(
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

__device__ __forceinline__ void v151_mma_rr(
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

__device__ __forceinline__ float v151_exp2(float x) {
    float r; asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r;
}

__device__ __forceinline__ uint32_t v151_pack_h2(half x, half y) {
    half2 v = __halves2half2(x, y); return *reinterpret_cast<const uint32_t*>(&v);
}

template <int D>
__global__ void pack_flash_v6_chunk_kernel(
    const double* __restrict__ queries, const float* __restrict__ points32,
    half* __restrict__ Q_hi, half* __restrict__ Q_lo_tiled,
    half* __restrict__ P_hi, half* __restrict__ P_lo,
    double* __restrict__ norms, int row_begin, int row_end, int N) {
    const int lane = threadIdx.x & 31;
    const int row = row_begin + (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= row_end) return;
    if (row >= N) {
        for (int col = lane; col < D; col += 32) {
            const int dst = (((row >> 4) * (D >> 2) + (col >> 2)) << 6) + ((row & 15) << 2) + (col & 3);
            Q_lo_tiled[dst] = __float2half(0.0f);
        }
        return;
    }
    double pn = 0.0, qn = 0.0;
    const long base = static_cast<long>(row) * D;
    const int rb = (row >> 4) * (D >> 2), ri = (row & 15) << 2;
    for (int col = lane; col < D; col += 32) {
        const long idx = base + col;
        const double p = static_cast<double>(points32[idx]);
        const double q = queries[idx];
        const half ph = __double2half(p), qh = __double2half(q);
        Q_hi[idx] = qh;
        P_hi[idx] = ph;
        P_lo[idx] = __double2half(p - __half2float(ph));
        const int dst = ((rb + (col >> 2)) << 6) + ri + (col & 3);
        Q_lo_tiled[dst] = __double2half(q - __half2float(qh));
        pn = fma(p, p, pn);
        qn = fma(q, q, qn);
    }
    pn = warp_reduce<false>(pn);
    qn = warp_reduce<false>(qn);
    if (lane == 0) {
        const bool ok = pn >= 0.25 * D && pn <= 3.0 * D && qn >= 2.25 * D && qn <= 225.0 * D;
        norms[row] = ok ? qn : -INFINITY;
    }
}

__global__ void check_inputs_f32(const double* norms, const float* gram,
                                 int count, int features, int* valid) {
    __shared__ double partials[4][8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    double ns = 0.0, gs = 0.0, gq = 0.0, tr = 0.0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) ns += norms[i];
    const int entries = features * features;
    for (int i = threadIdx.x; i < entries; i += blockDim.x) {
        const double v = static_cast<double>(gram[i]);
        gs += v; gq += v * v;
        if (i % (features + 1) == 0) tr += v;
    }
    ns = warp_reduce<false>(ns); gs = warp_reduce<false>(gs);
    gq = warp_reduce<false>(gq); tr = warp_reduce<false>(tr);
    if (lane == 0) { partials[0][warp]=ns; partials[1][warp]=gs; partials[2][warp]=gq; partials[3][warp]=tr; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double t[4] = {0,0,0,0};
        for (int p = 0; p < 8; ++p) for (int k = 0; k < 4; ++k) t[k] += partials[k][p];
        const double mn = t[0] / count;
        const double bias = t[1] / (static_cast<double>(count) * count);
        const double spread = t[2] * (0.5 * features);
        valid[0] = (mn >= 16.0 * features && bias < 8.0 * features / count && spread <= t[3] * t[3]) ? 1 : 0;
    }
}

__global__ void widen_p32_range_kernel(const float* __restrict__ in, double* __restrict__ out,
                                       long begin, long count) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[begin + i] = static_cast<double>(in[begin + i]);
}

// -------------------- Fused Prep Kernel (p32 + m64 -> q64, Q_hi, Q_lo_tiled, P_hi, P_lo, norms) --------------------
template <int D>
__global__ void __launch_bounds__(256)
fused_prep_p32_kernel(
    const float* __restrict__ p32, const double* __restrict__ m64,
    double* __restrict__ q64, half* __restrict__ Q_hi, half* __restrict__ Q_lo_tiled,
    half* __restrict__ P_hi, half* __restrict__ P_lo, double* __restrict__ norms,
    int row_begin, int row_end, int N) {
    constexpr int Rows = 16;
    constexpr int OutPerLane = D / 32; // 4 for D=128, 3 for D=96, 2 for D=64
    __shared__ double p_s[Rows][D + 1];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int row0 = row_begin + blockIdx.x * Rows;
    for (int i = tid; i < Rows * D; i += 256) {
        int r = i / D, c = i - r * D, gr = row0 + r;
        double pv = (gr < N) ? double(p32[long(gr) * D + c]) : 0.0;
        p_s[r][c] = pv;
        if (gr < N) {
            half ph = __double2half(pv);
            P_hi[long(gr) * D + c] = ph;
            P_lo[long(gr) * D + c] = __double2half(pv - __half2float(ph));
        }
    }
    __syncthreads();
    double acc0[OutPerLane], acc1[OutPerLane];
    #pragma unroll
    for (int o = 0; o < OutPerLane; ++o) { acc0[o] = 0.0; acc1[o] = 0.0; }
    const int r0 = warp * 2, r1 = warp * 2 + 1;
    #pragma unroll 4
    for (int k = 0; k < D; ++k) {
        double p0 = p_s[r0][k], p1 = p_s[r1][k];
        const double* mk = m64 + k * D + lane;
        #pragma unroll
        for (int o = 0; o < OutPerLane; ++o) {
            double mv = __ldg(mk + o * 32);
            acc0[o] = fma(p0, mv, acc0[o]);
            acc1[o] = fma(p1, mv, acc1[o]);
        }
    }
    for (int rr = 0; rr < 2; ++rr) {
        int r_loc = warp * 2 + rr;
        int gr = row0 + r_loc;
        if (gr >= row_end) continue;
        if (gr >= N) {
            #pragma unroll
            for (int o = 0; o < OutPerLane; ++o) {
                int col = lane + o * 32;
                int dst = (((gr >> 4) * (D >> 2) + (col >> 2)) << 6) + ((gr & 15) << 2) + (col & 3);
                Q_lo_tiled[dst] = __float2half(0.0f);
            }
            continue;
        }
        double pn = 0.0, qn = 0.0;
        const int rb = (gr >> 4) * (D >> 2), ri = (gr & 15) << 2;
        #pragma unroll
        for (int o = 0; o < OutPerLane; ++o) {
            int col = lane + o * 32;
            long idx = long(gr) * D + col;
            double q = (rr == 0) ? acc0[o] : acc1[o];
            double p = p_s[r_loc][col];
            q64[idx] = q;
            half qh = __double2half(q);
            Q_hi[idx] = qh;
            int dst = ((rb + (col >> 2)) << 6) + ri + (col & 3);
            Q_lo_tiled[dst] = __double2half(q - __half2float(qh));
            pn = fma(p, p, pn); qn = fma(q, q, qn);
        }
        #pragma unroll
        for (int sh = 16; sh; sh >>= 1) {
            pn += __shfl_xor_sync(0xffffffffu, pn, sh);
            qn += __shfl_xor_sync(0xffffffffu, qn, sh);
        }
        if (lane == 0) {
            const bool ok = pn >= 0.25 * D && pn <= 3.0 * D && qn >= 2.25 * D && qn <= 225.0 * D;
            norms[gr] = ok ? qn : -INFINITY;
        }
    }
}

// -------------------- Flash v11 (0-conflict swz16 + LDS.128 + DualS + UseCg) --------------------
template <int D>
__device__ __forceinline__ int v11_swz16(int row, int col) {
    if (D == 128) return col ^ ((((row & 3) << 1) | ((row >> 3) & 1)) << 3);
    return col ^ (((row & 3) ^ ((row >> 3) & 1)) << 3);
}

__device__ __forceinline__ int4 v11_ld_cg_v4(const void* ptr) {
    int4 r; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}

template <int D>
__global__ void __launch_bounds__(256)
fused_prep_v11_kernel(
    const float* __restrict__ p32, const double* __restrict__ m64,
    double* __restrict__ q64, half* __restrict__ Q_hi, uint4* __restrict__ Q_lo_v4,
    half* __restrict__ P_hi, half* __restrict__ P_lo, double* __restrict__ norms,
    int row_begin, int row_end, int N) {
    constexpr int Rows = 16, OutPerLane = D / 32;
    __shared__ double p_s[Rows][D + 1];
    __shared__ half qlo_s[Rows][D];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = row_begin + blockIdx.x * Rows;
    for (int i = tid; i < Rows * D; i += 256) {
        int r = i / D, c = i - r * D, gr = row0 + r;
        double pv = (gr < N) ? double(p32[long(gr) * D + c]) : 0.0;
        p_s[r][c] = pv;
        if (gr < N) {
            half ph = __double2half(pv);
            P_hi[long(gr) * D + c] = ph;
            P_lo[long(gr) * D + c] = __double2half(pv - __half2float(ph));
        }
    }
    __syncthreads();
    double acc0[OutPerLane], acc1[OutPerLane];
    #pragma unroll
    for (int o = 0; o < OutPerLane; ++o) { acc0[o] = 0.0; acc1[o] = 0.0; }
    const int r0 = warp * 2, r1 = warp * 2 + 1;
    #pragma unroll 4
    for (int k = 0; k < D; ++k) {
        double p0 = p_s[r0][k], p1 = p_s[r1][k];
        const double* mk = m64 + k * D + lane;
        #pragma unroll
        for (int o = 0; o < OutPerLane; ++o) {
            double mv = __ldg(mk + o * 32);
            acc0[o] = fma(p0, mv, acc0[o]);
            acc1[o] = fma(p1, mv, acc1[o]);
        }
    }
    for (int rr = 0; rr < 2; ++rr) {
        int r_loc = warp * 2 + rr, gr = row0 + r_loc;
        double pn = 0.0, qn = 0.0;
        #pragma unroll
        for (int o = 0; o < OutPerLane; ++o) {
            int col = lane + o * 32;
            double q = (rr == 0) ? acc0[o] : acc1[o];
            double p = p_s[r_loc][col];
            if (gr < N) q64[long(gr) * D + col] = q;
            half qh = (gr < N) ? __double2half(q) : __float2half(0.0f);
            half ql = (gr < N) ? __double2half(q - __half2float(qh)) : __float2half(0.0f);
            if (gr < N) Q_hi[long(gr) * D + col] = qh;
            qlo_s[r_loc][col] = ql;
            pn = fma(p, p, pn); qn = fma(q, q, qn);
        }
        #pragma unroll
        for (int sh = 16; sh; sh >>= 1) {
            pn += __shfl_xor_sync(0xffffffffu, pn, sh);
            qn += __shfl_xor_sync(0xffffffffu, qn, sh);
        }
        if (lane == 0 && gr < N) {
            const bool ok = pn >= 0.25 * D && pn <= 3.0 * D && qn >= 2.25 * D && qn <= 225.0 * D;
            norms[gr] = ok ? qn : -INFINITY;
        }
    }
    __syncthreads();
    const int qp = (lane >> 2) & 3, t = lane & 3, h = (lane >> 4) & 1;
    const int r_a = (qp & 1) * 8 + h * 4 + t;
    const int tile_row = row0 >> 4;
    if (warp == 0 && (qp >> 1) == 0 && row0 + r_a < row_end) {
        for (int k0 = 0; k0 < D; k0 += 8) {
            Q_lo_v4[(long(tile_row) * (D >> 3) + (k0 >> 3)) * 16 + r_a] =
                *reinterpret_cast<const uint4*>(&qlo_s[r_a][k0]);
        }
    }
}

template <int D, int BN, int MaxCands, bool FullTile, bool SingleS, bool QloInSmem>
__device__ __forceinline__ void v11_tile_step(
    const half* Qw_hi, const uint4* Qw_lo_v4, const half* Qw_lo_s,
    const half* P_hi_cur, const half* P_lo_cur,
    unsigned short* __restrict__ indices, int* __restrict__ overflow_flag,
    int gr0, int gr1, int q_end, int j0, int k_lim,
    int r_a, int c_b_rc, int c0_in, int t, int h, int lane,
    bool is_r1, bool is_n8, float scale_l2e, float dist_unscaled,
    float& m_run0, float& m_run1, double& l0, double& l1, int& cnt0, int& cnt1,
    float O[D / 16][8]) {
    constexpr int NTiles = BN / 16, DTiles = D / 16;
    float Sh[NTiles][8];
    float Sl[SingleS ? 1 : NTiles][8];
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) for (int e = 0; e < 8; ++e) Sh[nt][e] = 0.0f;
    if (!SingleS) {
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) for (int e = 0; e < 8; ++e) Sl[nt][e] = 0.0f;
    }
    #pragma unroll
    for (int k0 = 0; k0 < D; k0 += 8) {
        int ks = v11_swz16<D>(r_a, k0);
        uint4 qh4 = *reinterpret_cast<const uint4*>(Qw_hi + r_a * D + ks);
        uint32_t ah0[2] = {qh4.x, qh4.y}, ah1[2] = {qh4.z, qh4.w};
        uint32_t al0[2], al1[2];
        if (QloInSmem) {
            uint4 ql4 = *reinterpret_cast<const uint4*>(Qw_lo_s + r_a * D + ks);
            al0[0] = ql4.x; al0[1] = ql4.y; al1[0] = ql4.z; al1[1] = ql4.w;
        } else {
            uint4 ql4 = __ldg(Qw_lo_v4 + (k0 >> 3) * 16);
            al0[0] = ql4.x; al0[1] = ql4.y; al1[0] = ql4.z; al1[1] = ql4.w;
        }
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            int pr = nt * 16 + c_b_rc, ps = pr * D + v11_swz16<D>(pr, k0);
            uint4 bh4 = *reinterpret_cast<const uint4*>(P_hi_cur + ps);
            uint32_t bh0[2] = {bh4.x, bh4.y}, bh1[2] = {bh4.z, bh4.w};
            v151_mma_rc(Sh[nt], ah0, bh0, Sh[nt]);
            v151_mma_rc(Sh[nt], ah1, bh1, Sh[nt]);
            if (SingleS) { v151_mma_rc(Sh[nt], al0, bh0, Sh[nt]); v151_mma_rc(Sh[nt], al1, bh1, Sh[nt]); }
            else         { v151_mma_rc(Sl[nt], al0, bh0, Sl[nt]); v151_mma_rc(Sl[nt], al1, bh1, Sl[nt]); }
        }
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            int pr = nt * 16 + c_b_rc, ps = pr * D + v11_swz16<D>(pr, k0);
            uint4 bl4 = *reinterpret_cast<const uint4*>(P_lo_cur + ps);
            uint32_t bl0[2] = {bl4.x, bl4.y}, bl1[2] = {bl4.z, bl4.w};
            if (SingleS) { v151_mma_rc(Sh[nt], ah0, bl0, Sh[nt]); v151_mma_rc(Sh[nt], ah1, bl1, Sh[nt]); }
            else         { v151_mma_rc(Sl[nt], ah0, bl0, Sl[nt]); v151_mma_rc(Sl[nt], ah1, bl1, Sl[nt]); }
        }
    }
    float tm0 = m_run0, tm1 = m_run1;
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        if (!SingleS) for (int e = 0; e < 8; ++e) Sh[nt][e] += Sl[nt][e];
        if (FullTile) {
            tm0 = fmaxf(tm0, fmaxf(fmaxf(Sh[nt][0], Sh[nt][1]), fmaxf(Sh[nt][4], Sh[nt][5])));
            tm1 = fmaxf(tm1, fmaxf(fmaxf(Sh[nt][2], Sh[nt][3]), fmaxf(Sh[nt][6], Sh[nt][7])));
        } else {
            int cb = j0 + nt * 16 + c0_in;
            if (cb + 0 < k_lim) { tm0 = fmaxf(tm0, Sh[nt][0]); tm1 = fmaxf(tm1, Sh[nt][2]); }
            if (cb + 1 < k_lim) { tm0 = fmaxf(tm0, Sh[nt][1]); tm1 = fmaxf(tm1, Sh[nt][3]); }
            if (cb + 4 < k_lim) { tm0 = fmaxf(tm0, Sh[nt][4]); tm1 = fmaxf(tm1, Sh[nt][6]); }
            if (cb + 5 < k_lim) { tm0 = fmaxf(tm0, Sh[nt][5]); tm1 = fmaxf(tm1, Sh[nt][7]); }
        }
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2)); tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 8));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2)); tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 8));
    if (tm0 > m_run0) {
        if (m_run0 > -1e29f) {
            float a0 = v151_exp2((m_run0 - tm0) * scale_l2e);
            l0 *= double(a0);
            #pragma unroll
            for (int di = 0; di < DTiles; ++di) { O[di][0] *= a0; O[di][1] *= a0; O[di][4] *= a0; O[di][5] *= a0; }
        }
        m_run0 = tm0;
    }
    if (tm1 > m_run1) {
        if (m_run1 > -1e29f) {
            float a1 = v151_exp2((m_run1 - tm1) * scale_l2e);
            l1 *= double(a1);
            #pragma unroll
            for (int di = 0; di < DTiles; ++di) { O[di][2] *= a1; O[di][3] *= a1; O[di][6] *= a1; O[di][7] *= a1; }
        }
        m_run1 = tm1;
    }
    const float th0 = m_run0 - dist_unscaled, th1 = m_run1 - dist_unscaled;
    const float bias0 = fmaf(-m_run0, scale_l2e, 20.0f);
    const float bias1 = fmaf(-m_run1, scale_l2e, 20.0f);
    float l0_t = 0.0f, l1_t = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        const int gc = j0 + nt * 16 + c0_in;
        bool i00 = (FullTile || gc + 0 < k_lim) && (Sh[nt][0] >= th0);
        bool i01 = (FullTile || gc + 1 < k_lim) && (Sh[nt][1] >= th0);
        bool i04 = (FullTile || gc + 4 < k_lim) && (Sh[nt][4] >= th0);
        bool i05 = (FullTile || gc + 5 < k_lim) && (Sh[nt][5] >= th0);
        bool i10 = (FullTile || gc + 0 < k_lim) && (Sh[nt][2] >= th1);
        bool i11 = (FullTile || gc + 1 < k_lim) && (Sh[nt][3] >= th1);
        bool i14 = (FullTile || gc + 4 < k_lim) && (Sh[nt][6] >= th1);
        bool i15 = (FullTile || gc + 5 < k_lim) && (Sh[nt][7] >= th1);
        int c0 = i00 + i01 + i04 + i05, c1 = i10 + i11 + i14 + i15;
        if (__any_sync(0xffffffffu, (c0 | c1) != 0)) {
            int c0x = __shfl_xor_sync(0xffffffffu, c0, 2), p0 = c0 + c0x, p0x = __shfl_xor_sync(0xffffffffu, p0, 8), t0 = p0 + p0x;
            int pos0 = cnt0 + ((lane & 2) ? c0x : 0) + ((lane & 8) ? p0x : 0); cnt0 += t0;
            if (c0 && gr0 < q_end) {
                if (cnt0 <= MaxCands) {
                    long b = long(gr0) * MaxCands;
                    if (i00) indices[b + pos0++] = (unsigned short)(gc + 0);
                    if (i01) indices[b + pos0++] = (unsigned short)(gc + 1);
                    if (i04) indices[b + pos0++] = (unsigned short)(gc + 4);
                    if (i05) indices[b + pos0++] = (unsigned short)(gc + 5);
                } else atomicExch(overflow_flag, 1);
            }
            int c1x = __shfl_xor_sync(0xffffffffu, c1, 2), p1 = c1 + c1x, p1x = __shfl_xor_sync(0xffffffffu, p1, 8), t1 = p1 + p1x;
            int pos1 = cnt1 + ((lane & 2) ? c1x : 0) + ((lane & 8) ? p1x : 0); cnt1 += t1;
            if (c1 && gr1 < q_end) {
                if (cnt1 <= MaxCands) {
                    long b = long(gr1) * MaxCands;
                    if (i10) indices[b + pos1++] = (unsigned short)(gc + 0);
                    if (i11) indices[b + pos1++] = (unsigned short)(gc + 1);
                    if (i14) indices[b + pos1++] = (unsigned short)(gc + 4);
                    if (i15) indices[b + pos1++] = (unsigned short)(gc + 5);
                } else atomicExch(overflow_flag, 1);
            }
        }
        float w00 = (!i00 && (FullTile || gc + 0 < k_lim)) ? v151_exp2(fmaf(Sh[nt][0], scale_l2e, bias0)) : 0.0f;
        float w01 = (!i01 && (FullTile || gc + 1 < k_lim)) ? v151_exp2(fmaf(Sh[nt][1], scale_l2e, bias0)) : 0.0f;
        float w04 = (!i04 && (FullTile || gc + 4 < k_lim)) ? v151_exp2(fmaf(Sh[nt][4], scale_l2e, bias0)) : 0.0f;
        float w05 = (!i05 && (FullTile || gc + 5 < k_lim)) ? v151_exp2(fmaf(Sh[nt][5], scale_l2e, bias0)) : 0.0f;
        float w10 = (!i10 && (FullTile || gc + 0 < k_lim)) ? v151_exp2(fmaf(Sh[nt][2], scale_l2e, bias1)) : 0.0f;
        float w11 = (!i11 && (FullTile || gc + 1 < k_lim)) ? v151_exp2(fmaf(Sh[nt][3], scale_l2e, bias1)) : 0.0f;
        float w14 = (!i14 && (FullTile || gc + 4 < k_lim)) ? v151_exp2(fmaf(Sh[nt][6], scale_l2e, bias1)) : 0.0f;
        float w15 = (!i15 && (FullTile || gc + 5 < k_lim)) ? v151_exp2(fmaf(Sh[nt][7], scale_l2e, bias1)) : 0.0f;
        l0_t += (w00 + w01) + (w04 + w05);
        l1_t += (w10 + w11) + (w14 + w15);
        uint32_t pk0 = v151_pack_h2(__float2half_rn(w00), __float2half_rn(w01));
        uint32_t pk1 = v151_pack_h2(__float2half_rn(w04), __float2half_rn(w05));
        uint32_t pk2 = v151_pack_h2(__float2half_rn(w10), __float2half_rn(w11));
        uint32_t pk3 = v151_pack_h2(__float2half_rn(w14), __float2half_rn(w15));
        uint32_t rl = __shfl_xor_sync(0xffffffffu, is_r1 ? pk0 : pk2, 2);
        uint32_t rh = __shfl_xor_sync(0xffffffffu, is_r1 ? pk1 : pk3, 2);
        uint32_t g00 = is_r1 ? rl : pk0, g01 = is_r1 ? pk2 : rl;
        uint32_t g10 = is_r1 ? rh : pk1, g11 = is_r1 ? pk3 : rh;
        uint32_t o00 = __shfl_xor_sync(0xffffffffu, g00, 8);
        uint32_t o01 = __shfl_xor_sync(0xffffffffu, g01, 8);
        uint32_t o10 = __shfl_xor_sync(0xffffffffu, g10, 8);
        uint32_t o11 = __shfl_xor_sync(0xffffffffu, g11, 8);
        uint32_t ak[4][2] = {
            {is_n8 ? o00 : g00, is_n8 ? o01 : g01},
            {is_n8 ? o10 : g10, is_n8 ? o11 : g11},
            {is_n8 ? g00 : o00, is_n8 ? g01 : o01},
            {is_n8 ? g10 : o10, is_n8 ? g11 : o11},
        };
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int kb = nt * 16 + kk * 4 + t;
            #pragma unroll
            for (int di = 0; di < DTiles; ++di) {
                int cb = di * 16 + ((lane >> 3) & 1) * 8 + h * 4;
                int c8 = cb & ~7;
                int ps = kb * D + v11_swz16<D>(kb, c8) + (cb & 7);
                uint2 bv = *reinterpret_cast<const uint2*>(P_hi_cur + ps);
                uint32_t b_hi[2] = {bv.x, bv.y};
                v151_mma_rr(O[di], ak[kk], b_hi, O[di]);
            }
        }
    }
    l0 += double(l0_t) * (1.0 / 1048576.0);
    l1 += double(l1_t) * (1.0 / 1048576.0);
}

template <int D, int BM, int BN, int PresampleTiles, int MaxCands,
          bool SingleS, bool DoubleBuf, bool UseCg, bool QloInSmem, int MinBlocks>
__global__ void __launch_bounds__((BM / 16) * 32, MinBlocks)
flash_v11_kernel(
    const half* __restrict__ Q_hi, const uint4* __restrict__ Q_lo_v4,
    const half* __restrict__ P_hi, const half* __restrict__ P_lo,
    unsigned short* __restrict__ indices, int* __restrict__ lengths,
    double* __restrict__ totals, float* __restrict__ peaks, float* __restrict__ tail,
    int* __restrict__ overflow_flag, int N, float scale, float refine_dist, float tail_scale) {
    constexpr int Warps = BM / 16, NThr = Warps * 32, DTiles = D / 16, NTiles = BN / 16, DVecs = D / 8;
    extern __shared__ __align__(16) half smem[];
    half* Q_hi_s = smem;
    half* Q_lo_s = QloInSmem ? (Q_hi_s + BM * D) : nullptr;
    half* P_hi_s = QloInSmem ? (Q_lo_s + BM * D) : (Q_hi_s + BM * D);
    half* P_lo_s = P_hi_s + (DoubleBuf ? 2 : 1) * BN * D;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, qp = (lane >> 2) & 3, t = lane & 3, h = (lane >> 4) & 1;
    const int m_off = (qp & 1) * 8, n_off = (qp >> 1) * 8, r_a = m_off + h * 4 + t, c_b_rc = n_off + h * 4 + t;
    const int r0_in = m_off + h * 4 + (t & 1), r1_in = r0_in + 2, c0_in = n_off + (t & 2);
    const bool is_r1 = (lane & 2) != 0, is_n8 = (lane & 8) != 0;
    const int block_row0 = blockIdx.x * BM, gr0 = block_row0 + warp * 16 + r0_in, gr1 = block_row0 + warp * 16 + r1_in;

    for (int idx = tid; idx < BM * DVecs; idx += NThr) {
        int r = idx / DVecs, c = (idx % DVecs) * 8, gr = block_row0 + r, dst = r * D + v11_swz16<D>(r, c);
        *reinterpret_cast<int4*>(Q_hi_s + dst) = (gr < N) ? *reinterpret_cast<const int4*>(Q_hi + long(gr) * D + c) : make_int4(0, 0, 0, 0);
    }
    const uint4* Qw_lo_v4 = Q_lo_v4 + (long((block_row0 >> 4) + warp) * (D >> 3)) * 16 + r_a;
    if (QloInSmem) {
        __syncthreads();
        if ((qp >> 1) == 0) {
            for (int k0 = 0; k0 < D; k0 += 8) {
                *reinterpret_cast<uint4*>(Q_lo_s + warp * 16 * D + r_a * D + v11_swz16<D>(r_a, k0)) =
                    __ldg(Qw_lo_v4 + (k0 >> 3) * 16);
            }
        }
    }
    __syncthreads();

    const half* Qw_hi = Q_hi_s + warp * 16 * D;
    const half* Qw_lo_s = QloInSmem ? (Q_lo_s + warp * 16 * D) : nullptr;
    const float scale_l2e = scale * 1.4426950408889634f, dist_unscaled = refine_dist / scale;
    float m_run0 = -1e30f, m_run1 = -1e30f;
    double l0 = 0.0, l1 = 0.0;
    int cnt0 = 0, cnt1 = 0;
    float O[DTiles][8];
    #pragma unroll
    for (int di = 0; di < DTiles; ++di) for (int e = 0; e < 8; ++e) O[di][e] = 0.0f;

    if (PresampleTiles > 0) {
        const int ntt = (N + BN - 1) / BN, st = max(1, ntt / PresampleTiles);
        for (int ti = 0; ti < PresampleTiles; ++ti) {
            const int j0 = (ti * st) * BN;
            if (j0 >= N) break;
            for (int idx = tid; idx < BN * DVecs; idx += NThr) {
                int r = idx / DVecs, c = (idx % DVecs) * 8, gk = j0 + r, dst = r * D + v11_swz16<D>(r, c);
                *reinterpret_cast<int4*>(P_hi_s + dst) = (gk < N)
                    ? (UseCg ? v11_ld_cg_v4(P_hi + long(gk) * D + c) : *reinterpret_cast<const int4*>(P_hi + long(gk) * D + c))
                    : make_int4(0, 0, 0, 0);
            }
            __syncthreads();
            float S[NTiles][8];
            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) for (int e = 0; e < 8; ++e) S[nt][e] = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < D; k0 += 8) {
                int ks = v11_swz16<D>(r_a, k0);
                uint4 qh4 = *reinterpret_cast<const uint4*>(Qw_hi + r_a * D + ks);
                uint32_t ah0[2] = {qh4.x, qh4.y}, ah1[2] = {qh4.z, qh4.w};
                #pragma unroll
                for (int nt = 0; nt < NTiles; ++nt) {
                    int pr = nt * 16 + c_b_rc, ps = pr * D + v11_swz16<D>(pr, k0);
                    uint4 bh4 = *reinterpret_cast<const uint4*>(P_hi_s + ps);
                    uint32_t bh0[2] = {bh4.x, bh4.y}, bh1[2] = {bh4.z, bh4.w};
                    v151_mma_rc(S[nt], ah0, bh0, S[nt]);
                    v151_mma_rc(S[nt], ah1, bh1, S[nt]);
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
        m_run0 = fmaxf(m_run0, __shfl_xor_sync(0xffffffffu, m_run0, 2)); m_run0 = fmaxf(m_run0, __shfl_xor_sync(0xffffffffu, m_run0, 8));
        m_run1 = fmaxf(m_run1, __shfl_xor_sync(0xffffffffu, m_run1, 2)); m_run1 = fmaxf(m_run1, __shfl_xor_sync(0xffffffffu, m_run1, 8));
    }

    const int num_tiles = (N + BN - 1) / BN, full_tiles = N / BN;
    auto load_tile = [&](int buf, int j0, bool full) {
        half* phi = P_hi_s + buf * BN * D; half* plo = P_lo_s + buf * BN * D;
        for (int idx = tid; idx < BN * DVecs; idx += NThr) {
            int r = idx / DVecs, c = (idx % DVecs) * 8, gk = j0 + r, dst = r * D + v11_swz16<D>(r, c);
            if (full || gk < N) {
                *reinterpret_cast<int4*>(phi + dst) = UseCg ? v11_ld_cg_v4(P_hi + long(gk) * D + c) : *reinterpret_cast<const int4*>(P_hi + long(gk) * D + c);
                *reinterpret_cast<int4*>(plo + dst) = UseCg ? v11_ld_cg_v4(P_lo + long(gk) * D + c) : *reinterpret_cast<const int4*>(P_lo + long(gk) * D + c);
            } else {
                int4 z = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(phi + dst) = z; *reinterpret_cast<int4*>(plo + dst) = z;
            }
        }
    };

    if (DoubleBuf) {
        if (num_tiles > 0) load_tile(0, 0, full_tiles > 0);
        __syncthreads();
        for (int ti = 0; ti < full_tiles; ++ti) {
            int cur = ti & 1, nxt = cur ^ 1, j0 = ti * BN;
            if (ti + 1 < num_tiles) load_tile(nxt, (ti + 1) * BN, (ti + 1) < full_tiles);
            v11_tile_step<D, BN, MaxCands, true, SingleS, QloInSmem>(
                Qw_hi, Qw_lo_v4, Qw_lo_s, P_hi_s + cur * BN * D, P_lo_s + cur * BN * D,
                indices, overflow_flag, gr0, gr1, N, j0, N, r_a, c_b_rc, c0_in, t, h, lane,
                is_r1, is_n8, scale_l2e, dist_unscaled, m_run0, m_run1, l0, l1, cnt0, cnt1, O);
            __syncthreads();
        }
        if (num_tiles > full_tiles) {
            int cur = full_tiles & 1, j0 = full_tiles * BN;
            v11_tile_step<D, BN, MaxCands, false, SingleS, QloInSmem>(
                Qw_hi, Qw_lo_v4, Qw_lo_s, P_hi_s + cur * BN * D, P_lo_s + cur * BN * D,
                indices, overflow_flag, gr0, gr1, N, j0, N, r_a, c_b_rc, c0_in, t, h, lane,
                is_r1, is_n8, scale_l2e, dist_unscaled, m_run0, m_run1, l0, l1, cnt0, cnt1, O);
        }
    } else {
        for (int ti = 0; ti < full_tiles; ++ti) {
            int j0 = ti * BN; load_tile(0, j0, true); __syncthreads();
            v11_tile_step<D, BN, MaxCands, true, SingleS, QloInSmem>(
                Qw_hi, Qw_lo_v4, Qw_lo_s, P_hi_s, P_lo_s,
                indices, overflow_flag, gr0, gr1, N, j0, N, r_a, c_b_rc, c0_in, t, h, lane,
                is_r1, is_n8, scale_l2e, dist_unscaled, m_run0, m_run1, l0, l1, cnt0, cnt1, O);
            __syncthreads();
        }
        if (num_tiles > full_tiles) {
            int j0 = full_tiles * BN; load_tile(0, j0, false); __syncthreads();
            v11_tile_step<D, BN, MaxCands, false, SingleS, QloInSmem>(
                Qw_hi, Qw_lo_v4, Qw_lo_s, P_hi_s, P_lo_s,
                indices, overflow_flag, gr0, gr1, N, j0, N, r_a, c_b_rc, c0_in, t, h, lane,
                is_r1, is_n8, scale_l2e, dist_unscaled, m_run0, m_run1, l0, l1, cnt0, cnt1, O);
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2); l0 += __shfl_xor_sync(0xffffffffu, l0, 8);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2); l1 += __shfl_xor_sync(0xffffffffu, l1, 8);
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

// -------------------- Flash Tile Step with FusedExp (+20 exp2 bias = *1048576) --------------------
template <int D, int BN, int MaxCands, bool FullTile, bool FusedExp>
__device__ __forceinline__ void v152_flash_tile_step(
    const half* Qw_hi, const uint2* Qw_lo_t,
    const half* P_hi_cur, const half* P_lo_cur,
    unsigned short* __restrict__ indices, int* __restrict__ overflow_flag,
    int gr0, int gr1, int j0, int N, int r_a, int c_b_rc, int c0_in, int n_off, int t, int h, int lane,
    bool is_r1, bool is_n8, float scale_l2e, float dist_unscaled, float tail_scale,
    float& m_run0, float& m_run1, double& l0, double& l1, int& cnt0, int& cnt1,
    float O[D / 16][8]) {
    constexpr int NTiles = BN / 16, DTiles = D / 16, DSwz = (D == 128) ? 7 : 3;
    float Sh[NTiles][8], Sl[NTiles][8];
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) { Sh[nt][e] = 0.0f; Sl[nt][e] = 0.0f; }
    }
    #pragma unroll
    for (int k0 = 0; k0 < D; k0 += 4) {
        int ks = swz8_f<DSwz>(r_a, k0);
        uint2 avh = *reinterpret_cast<const uint2*>(Qw_hi + r_a * D + ks);
        uint32_t ah[2] = {avh.x, avh.y};
        uint2 avl = __ldg(Qw_lo_t + (k0 >> 2) * 16);
        uint32_t al[2] = {avl.x, avl.y};
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            int pr = nt * 16 + c_b_rc, ps = pr * D + swz8_f<DSwz>(pr, k0);
            uint2 bh = *reinterpret_cast<const uint2*>(P_hi_cur + ps); uint32_t b_hi[2] = {bh.x, bh.y};
            v151_mma_rc(Sh[nt], ah, b_hi, Sh[nt]);
            v151_mma_rc(Sl[nt], al, b_hi, Sl[nt]);
        }
        #pragma unroll
        for (int nt = 0; nt < NTiles; ++nt) {
            int pr = nt * 16 + c_b_rc, ps = pr * D + swz8_f<DSwz>(pr, k0);
            uint2 bl = *reinterpret_cast<const uint2*>(P_lo_cur + ps); uint32_t b_lo[2] = {bl.x, bl.y};
            v151_mma_rc(Sl[nt], ah, b_lo, Sl[nt]);
        }
    }
    float tm0 = m_run0, tm1 = m_run1;
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) Sh[nt][e] += Sl[nt][e];
        if (FullTile) {
            tm0 = fmaxf(tm0, fmaxf(fmaxf(Sh[nt][0], Sh[nt][1]), fmaxf(Sh[nt][4], Sh[nt][5])));
            tm1 = fmaxf(tm1, fmaxf(fmaxf(Sh[nt][2], Sh[nt][3]), fmaxf(Sh[nt][6], Sh[nt][7])));
        } else {
            int cb = j0 + nt * 16 + c0_in;
            if (cb + 0 < N) { tm0 = fmaxf(tm0, Sh[nt][0]); tm1 = fmaxf(tm1, Sh[nt][2]); }
            if (cb + 1 < N) { tm0 = fmaxf(tm0, Sh[nt][1]); tm1 = fmaxf(tm1, Sh[nt][3]); }
            if (cb + 4 < N) { tm0 = fmaxf(tm0, Sh[nt][4]); tm1 = fmaxf(tm1, Sh[nt][6]); }
            if (cb + 5 < N) { tm0 = fmaxf(tm0, Sh[nt][5]); tm1 = fmaxf(tm1, Sh[nt][7]); }
        }
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2)); tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 8));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2)); tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 8));
    if (tm0 > m_run0) {
        if (m_run0 > -1e29f) {
            float a0 = v151_exp2((m_run0 - tm0) * scale_l2e);
            l0 *= double(a0);
            #pragma unroll
            for (int di = 0; di < DTiles; ++di) { O[di][0] *= a0; O[di][1] *= a0; O[di][4] *= a0; O[di][5] *= a0; }
        }
        m_run0 = tm0;
    }
    if (tm1 > m_run1) {
        if (m_run1 > -1e29f) {
            float a1 = v151_exp2((m_run1 - tm1) * scale_l2e);
            l1 *= double(a1);
            #pragma unroll
            for (int di = 0; di < DTiles; ++di) { O[di][2] *= a1; O[di][3] *= a1; O[di][6] *= a1; O[di][7] *= a1; }
        }
        m_run1 = tm1;
    }
    const float th0 = m_run0 - dist_unscaled, th1 = m_run1 - dist_unscaled;
    const float bias0 = FusedExp ? fmaf(-m_run0, scale_l2e, 20.0f) : 0.0f;
    const float bias1 = FusedExp ? fmaf(-m_run1, scale_l2e, 20.0f) : 0.0f;
    float l0_t = 0.0f, l1_t = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < NTiles; ++nt) {
        const int gc = j0 + nt * 16 + c0_in;
        bool i00 = (FullTile || gc + 0 < N) && (Sh[nt][0] >= th0);
        bool i01 = (FullTile || gc + 1 < N) && (Sh[nt][1] >= th0);
        bool i04 = (FullTile || gc + 4 < N) && (Sh[nt][4] >= th0);
        bool i05 = (FullTile || gc + 5 < N) && (Sh[nt][5] >= th0);
        bool i10 = (FullTile || gc + 0 < N) && (Sh[nt][2] >= th1);
        bool i11 = (FullTile || gc + 1 < N) && (Sh[nt][3] >= th1);
        bool i14 = (FullTile || gc + 4 < N) && (Sh[nt][6] >= th1);
        bool i15 = (FullTile || gc + 5 < N) && (Sh[nt][7] >= th1);
        int c0 = i00 + i01 + i04 + i05, c1 = i10 + i11 + i14 + i15;
        if (__any_sync(0xffffffffu, (c0 | c1) != 0)) {
            int c0x = __shfl_xor_sync(0xffffffffu, c0, 2), p0 = c0 + c0x, p0x = __shfl_xor_sync(0xffffffffu, p0, 8), t0 = p0 + p0x;
            int pos0 = cnt0 + ((lane & 2) ? c0x : 0) + ((lane & 8) ? p0x : 0); cnt0 += t0;
            if (c0 && gr0 < N) {
                if (cnt0 <= MaxCands) {
                    long b = long(gr0) * MaxCands;
                    if (i00) indices[b + pos0++] = (unsigned short)(gc + 0);
                    if (i01) indices[b + pos0++] = (unsigned short)(gc + 1);
                    if (i04) indices[b + pos0++] = (unsigned short)(gc + 4);
                    if (i05) indices[b + pos0++] = (unsigned short)(gc + 5);
                } else atomicExch(overflow_flag, 1);
            }
            int c1x = __shfl_xor_sync(0xffffffffu, c1, 2), p1 = c1 + c1x, p1x = __shfl_xor_sync(0xffffffffu, p1, 8), t1 = p1 + p1x;
            int pos1 = cnt1 + ((lane & 2) ? c1x : 0) + ((lane & 8) ? p1x : 0); cnt1 += t1;
            if (c1 && gr1 < N) {
                if (cnt1 <= MaxCands) {
                    long b = long(gr1) * MaxCands;
                    if (i10) indices[b + pos1++] = (unsigned short)(gc + 0);
                    if (i11) indices[b + pos1++] = (unsigned short)(gc + 1);
                    if (i14) indices[b + pos1++] = (unsigned short)(gc + 4);
                    if (i15) indices[b + pos1++] = (unsigned short)(gc + 5);
                } else atomicExch(overflow_flag, 1);
            }
        }
        float w00=0,w01=0,w04=0,w05=0,w10=0,w11=0,w14=0,w15=0;
        if (FusedExp) {
            w00 = (!i00 && (FullTile || gc + 0 < N)) ? v151_exp2(fmaf(Sh[nt][0], scale_l2e, bias0)) : 0.0f;
            w01 = (!i01 && (FullTile || gc + 1 < N)) ? v151_exp2(fmaf(Sh[nt][1], scale_l2e, bias0)) : 0.0f;
            w04 = (!i04 && (FullTile || gc + 4 < N)) ? v151_exp2(fmaf(Sh[nt][4], scale_l2e, bias0)) : 0.0f;
            w05 = (!i05 && (FullTile || gc + 5 < N)) ? v151_exp2(fmaf(Sh[nt][5], scale_l2e, bias0)) : 0.0f;
            w10 = (!i10 && (FullTile || gc + 0 < N)) ? v151_exp2(fmaf(Sh[nt][2], scale_l2e, bias1)) : 0.0f;
            w11 = (!i11 && (FullTile || gc + 1 < N)) ? v151_exp2(fmaf(Sh[nt][3], scale_l2e, bias1)) : 0.0f;
            w14 = (!i14 && (FullTile || gc + 4 < N)) ? v151_exp2(fmaf(Sh[nt][6], scale_l2e, bias1)) : 0.0f;
            w15 = (!i15 && (FullTile || gc + 5 < N)) ? v151_exp2(fmaf(Sh[nt][7], scale_l2e, bias1)) : 0.0f;
            l0_t += (w00 + w01) + (w04 + w05);
            l1_t += (w10 + w11) + (w14 + w15);
        } else {
            if (!i00 && (FullTile || gc + 0 < N)) w00 = v151_exp2((Sh[nt][0] - m_run0) * scale_l2e);
            if (!i01 && (FullTile || gc + 1 < N)) w01 = v151_exp2((Sh[nt][1] - m_run0) * scale_l2e);
            if (!i04 && (FullTile || gc + 4 < N)) w04 = v151_exp2((Sh[nt][4] - m_run0) * scale_l2e);
            if (!i05 && (FullTile || gc + 5 < N)) w05 = v151_exp2((Sh[nt][5] - m_run0) * scale_l2e);
            if (!i10 && (FullTile || gc + 0 < N)) w10 = v151_exp2((Sh[nt][2] - m_run1) * scale_l2e);
            if (!i11 && (FullTile || gc + 1 < N)) w11 = v151_exp2((Sh[nt][3] - m_run1) * scale_l2e);
            if (!i14 && (FullTile || gc + 4 < N)) w14 = v151_exp2((Sh[nt][6] - m_run1) * scale_l2e);
            if (!i15 && (FullTile || gc + 5 < N)) w15 = v151_exp2((Sh[nt][7] - m_run1) * scale_l2e);
            l0_t += (w00 + w01) + (w04 + w05);
            l1_t += (w10 + w11) + (w14 + w15);
            w00 *= tail_scale; w01 *= tail_scale; w04 *= tail_scale; w05 *= tail_scale;
            w10 *= tail_scale; w11 *= tail_scale; w14 *= tail_scale; w15 *= tail_scale;
        }
        uint32_t pk0 = v151_pack_h2(__float2half_rn(w00), __float2half_rn(w01));
        uint32_t pk1 = v151_pack_h2(__float2half_rn(w04), __float2half_rn(w05));
        uint32_t pk2 = v151_pack_h2(__float2half_rn(w10), __float2half_rn(w11));
        uint32_t pk3 = v151_pack_h2(__float2half_rn(w14), __float2half_rn(w15));
        uint32_t rl = __shfl_xor_sync(0xffffffffu, is_r1 ? pk0 : pk2, 2);
        uint32_t rh = __shfl_xor_sync(0xffffffffu, is_r1 ? pk1 : pk3, 2);
        uint32_t g00 = is_r1 ? rl : pk0, g01 = is_r1 ? pk2 : rl;
        uint32_t g10 = is_r1 ? rh : pk1, g11 = is_r1 ? pk3 : rh;
        uint32_t o00 = __shfl_xor_sync(0xffffffffu, g00, 8);
        uint32_t o01 = __shfl_xor_sync(0xffffffffu, g01, 8);
        uint32_t o10 = __shfl_xor_sync(0xffffffffu, g10, 8);
        uint32_t o11 = __shfl_xor_sync(0xffffffffu, g11, 8);
        uint32_t ak[4][2] = {
            {is_n8 ? o00 : g00, is_n8 ? o01 : g01},
            {is_n8 ? o10 : g10, is_n8 ? o11 : g11},
            {is_n8 ? g00 : o00, is_n8 ? g01 : o01},
            {is_n8 ? g10 : o10, is_n8 ? g11 : o11},
        };
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int kb = nt * 16 + kk * 4 + t;
            #pragma unroll
            for (int di = 0; di < DTiles; ++di) {
                int cb = di * 16 + n_off + h * 4;
                int ps = kb * D + swz8_f<DSwz>(kb, cb);
                uint2 bv = *reinterpret_cast<const uint2*>(P_hi_cur + ps);
                uint32_t b_hi[2] = {bv.x, bv.y};
                v151_mma_rr(O[di], ak[kk], b_hi, O[di]);
            }
        }
    }
    if (FusedExp) {
        l0 += double(l0_t) * (1.0 / 1048576.0);
        l1 += double(l1_t) * (1.0 / 1048576.0);
    } else {
        l0 += double(l0_t);
        l1 += double(l1_t);
    }
}

// Flash v7 (BM=128, BN=64, 8 warps, Double-Buffered P_hi/P_lo, FusedExp, UseCg)
template <int D, int BN, int PresampleTiles, int MaxCands, bool FusedExp>
__global__ void __launch_bounds__(256, 1)
flash_v7_db128(
    const half* __restrict__ Q_hi, const half* __restrict__ Q_lo_tiled,
    const half* __restrict__ P_hi, const half* __restrict__ P_lo,
    unsigned short* __restrict__ indices, int* __restrict__ lengths,
    double* __restrict__ totals, float* __restrict__ peaks, float* __restrict__ tail,
    int* __restrict__ overflow_flag, int N, float scale, float refine_dist, float tail_scale) {
    constexpr int BM = 128, NTiles = BN / 16, DTiles = D / 16, DSwz = (D == 128) ? 7 : 3, DVecs = D / 8;
    extern __shared__ __align__(16) half smem[];
    half* Q_hi_s = smem;
    half* P_hi_s = Q_hi_s + BM * D;
    half* P_lo_s = P_hi_s + 2 * BN * D;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, qp = (lane >> 2) & 3, t = lane & 3, h = (lane >> 4) & 1;
    const int m_off = (qp & 1) * 8, n_off = (qp >> 1) * 8, r_a = m_off + h * 4 + t, c_b_rc = n_off + h * 4 + t;
    const int r0_in = m_off + h * 4 + (t & 1), r1_in = r0_in + 2, c0_in = n_off + (t & 2);
    const bool is_r1 = (lane & 2) != 0, is_n8 = (lane & 8) != 0;
    const int block_row0 = blockIdx.x * BM, gr0 = block_row0 + warp * 16 + r0_in, gr1 = block_row0 + warp * 16 + r1_in;
    int cnt0 = 0, cnt1 = 0;

    for (int idx = tid; idx < BM * DVecs; idx += 256) {
        int r = idx / DVecs, c = (idx % DVecs) * 8, gr = block_row0 + r, dst = r * D + swz8_f<DSwz>(r, c);
        *reinterpret_cast<int4*>(Q_hi_s + dst) = (gr < N) ? *reinterpret_cast<const int4*>(Q_hi + long(gr) * D + c) : make_int4(0, 0, 0, 0);
    }
    __syncthreads();
    const half* Qw_hi = Q_hi_s + warp * 16 * D;
    const uint2* Qw_lo_t = reinterpret_cast<const uint2*>(Q_lo_tiled) + (long((block_row0 >> 4) + warp) * (D >> 2)) * 16 + r_a;
    const float scale_l2e = scale * 1.4426950408889634f, dist_unscaled = refine_dist / scale;
    float m_run0 = -1e30f, m_run1 = -1e30f;

    if (PresampleTiles > 0) {
        const int ntt = (N + BN - 1) / BN, st = max(1, ntt / PresampleTiles);
        for (int ti = 0; ti < PresampleTiles; ++ti) {
            const int j0 = (ti * st) * BN; if (j0 >= N) break;
            for (int idx = tid; idx < BN * DVecs; idx += 256) {
                int r = idx / DVecs, c = (idx % DVecs) * 8, gk = j0 + r, dst = r * D + swz8_f<DSwz>(r, c);
                *reinterpret_cast<int4*>(P_hi_s + dst) = (gk < N) ? __ldcg(reinterpret_cast<const int4*>(P_hi + long(gk) * D + c)) : make_int4(0, 0, 0, 0);
            }
            __syncthreads();
            float S[NTiles][8];
            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) for (int e = 0; e < 8; ++e) S[nt][e] = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < D; k0 += 4) {
                int ks = swz8_f<DSwz>(r_a, k0);
                uint2 av = *reinterpret_cast<const uint2*>(Qw_hi + r_a * D + ks); uint32_t ah[2] = {av.x, av.y};
                #pragma unroll
                for (int nt = 0; nt < NTiles; ++nt) {
                    int pr = nt * 16 + c_b_rc, ps = pr * D + swz8_f<DSwz>(pr, k0);
                    uint2 bv = *reinterpret_cast<const uint2*>(P_hi_s + ps); uint32_t bh[2] = {bv.x, bv.y};
                    v151_mma_rc(S[nt], ah, bh, S[nt]);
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
        m_run0 = fmaxf(m_run0, __shfl_xor_sync(0xffffffffu, m_run0, 2)); m_run0 = fmaxf(m_run0, __shfl_xor_sync(0xffffffffu, m_run0, 8));
        m_run1 = fmaxf(m_run1, __shfl_xor_sync(0xffffffffu, m_run1, 2)); m_run1 = fmaxf(m_run1, __shfl_xor_sync(0xffffffffu, m_run1, 8));
    }

    float O[DTiles][8];
    #pragma unroll
    for (int di = 0; di < DTiles; ++di) for (int e = 0; e < 8; ++e) O[di][e] = 0.0f;
    double l0 = 0.0, l1 = 0.0;
    const int num_tiles = (N + BN - 1) / BN;
    const int full_tiles = N / BN;
    if (num_tiles > 0) {
        for (int idx = tid; idx < BN * DVecs; idx += 256) {
            int r = idx / DVecs, c = (idx % DVecs) * 8, dst = r * D + swz8_f<DSwz>(r, c);
            if (r < N) {
                *reinterpret_cast<int4*>(P_hi_s + dst) = __ldcg(reinterpret_cast<const int4*>(P_hi + long(r) * D + c));
                *reinterpret_cast<int4*>(P_lo_s + dst) = __ldcg(reinterpret_cast<const int4*>(P_lo + long(r) * D + c));
            } else {
                int4 z = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(P_hi_s + dst) = z;
                *reinterpret_cast<int4*>(P_lo_s + dst) = z;
            }
        }
        __syncthreads();
    }
    for (int t_idx = 0; t_idx < num_tiles; ++t_idx) {
        const int j0 = t_idx * BN, cur = t_idx & 1, nxt = cur ^ 1;
        const half* P_hi_cur = P_hi_s + cur * BN * D;
        const half* P_lo_cur = P_lo_s + cur * BN * D;
        if (t_idx + 1 < num_tiles) {
            const int j_nxt = (t_idx + 1) * BN;
            half* P_hi_nxt = P_hi_s + nxt * BN * D;
            half* P_lo_nxt = P_lo_s + nxt * BN * D;
            for (int idx = tid; idx < BN * DVecs; idx += 256) {
                int r = idx / DVecs, c = (idx % DVecs) * 8, gk = j_nxt + r, dst = r * D + swz8_f<DSwz>(r, c);
                if (gk < N) {
                    *reinterpret_cast<int4*>(P_hi_nxt + dst) = __ldcg(reinterpret_cast<const int4*>(P_hi + long(gk) * D + c));
                    *reinterpret_cast<int4*>(P_lo_nxt + dst) = __ldcg(reinterpret_cast<const int4*>(P_lo + long(gk) * D + c));
                } else {
                    int4 z = make_int4(0, 0, 0, 0);
                    *reinterpret_cast<int4*>(P_hi_nxt + dst) = z;
                    *reinterpret_cast<int4*>(P_lo_nxt + dst) = z;
                }
            }
        }
        if (t_idx < full_tiles) {
            v152_flash_tile_step<D, BN, MaxCands, true, FusedExp>(
                Qw_hi, Qw_lo_t, P_hi_cur, P_lo_cur, indices, overflow_flag,
                gr0, gr1, j0, N, r_a, c_b_rc, c0_in, n_off, t, h, lane, is_r1, is_n8,
                scale_l2e, dist_unscaled, tail_scale, m_run0, m_run1, l0, l1, cnt0, cnt1, O);
        } else {
            v152_flash_tile_step<D, BN, MaxCands, false, FusedExp>(
                Qw_hi, Qw_lo_t, P_hi_cur, P_lo_cur, indices, overflow_flag,
                gr0, gr1, j0, N, r_a, c_b_rc, c0_in, n_off, t, h, lane, is_r1, is_n8,
                scale_l2e, dist_unscaled, tail_scale, m_run0, m_run1, l0, l1, cnt0, cnt1, O);
        }
        __syncthreads();
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2); l0 += __shfl_xor_sync(0xffffffffu, l0, 8);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2); l1 += __shfl_xor_sync(0xffffffffu, l1, 8);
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

// Flash v6b (BM=64, BN=64, blk=2/SM, 48KB/36KB SMEM, FusedExp)
template <int D, int BN, int PresampleTiles, int MaxCands, int MinBlocks, bool FusedExp>
__global__ void __launch_bounds__(128, MinBlocks)
flash_v6b_nw1(
    const half* __restrict__ Q_hi, const half* __restrict__ Q_lo_tiled,
    const half* __restrict__ P_hi, const half* __restrict__ P_lo,
    unsigned short* __restrict__ indices, int* __restrict__ lengths,
    double* __restrict__ totals, float* __restrict__ peaks, float* __restrict__ tail,
    int* __restrict__ overflow_flag, int N, float scale, float refine_dist, float tail_scale) {
    constexpr int BM = 64, NTiles = BN / 16, DTiles = D / 16, DSwz = (D == 128) ? 7 : 3, DVecs = D / 8;
    extern __shared__ __align__(16) half smem[];
    half* Q_hi_s = smem; half* P_hi_s = Q_hi_s + BM * D; half* P_lo_s = P_hi_s + BN * D;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, qp = (lane >> 2) & 3, t = lane & 3, h = (lane >> 4) & 1;
    const int m_off = (qp & 1) * 8, n_off = (qp >> 1) * 8, r_a = m_off + h * 4 + t, c_b_rc = n_off + h * 4 + t;
    const int r0_in = m_off + h * 4 + (t & 1), r1_in = r0_in + 2, c0_in = n_off + (t & 2);
    const bool is_r1 = (lane & 2) != 0, is_n8 = (lane & 8) != 0;
    const int block_row0 = blockIdx.x * BM, gr0 = block_row0 + warp * 16 + r0_in, gr1 = block_row0 + warp * 16 + r1_in;
    int cnt0 = 0, cnt1 = 0;
    for (int idx = tid; idx < BM * DVecs; idx += 128) {
        int r = idx / DVecs, c = (idx % DVecs) * 8, gr = block_row0 + r, dst = r * D + swz8_f<DSwz>(r, c);
        *reinterpret_cast<int4*>(Q_hi_s + dst) = (gr < N) ? *reinterpret_cast<const int4*>(Q_hi + long(gr) * D + c) : make_int4(0, 0, 0, 0);
    }
    __syncthreads();
    const half* Qw_hi = Q_hi_s + warp * 16 * D;
    const uint2* Qw_lo_t = reinterpret_cast<const uint2*>(Q_lo_tiled) + (long((block_row0 >> 4) + warp) * (D >> 2)) * 16 + r_a;
    const float scale_l2e = scale * 1.4426950408889634f, dist_unscaled = refine_dist / scale;
    float m_run0 = -1e30f, m_run1 = -1e30f;
    if (PresampleTiles > 0) {
        const int ntt = (N + BN - 1) / BN, st = max(1, ntt / PresampleTiles);
        for (int ti = 0; ti < PresampleTiles; ++ti) {
            const int j0 = (ti * st) * BN; if (j0 >= N) break;
            for (int idx = tid; idx < BN * DVecs; idx += 128) {
                int r = idx / DVecs, c = (idx % DVecs) * 8, gk = j0 + r, dst = r * D + swz8_f<DSwz>(r, c);
                *reinterpret_cast<int4*>(P_hi_s + dst) = (gk < N) ? *reinterpret_cast<const int4*>(P_hi + long(gk) * D + c) : make_int4(0, 0, 0, 0);
            }
            __syncthreads();
            float S[NTiles][8];
            #pragma unroll
            for (int nt = 0; nt < NTiles; ++nt) for (int e = 0; e < 8; ++e) S[nt][e] = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < D; k0 += 4) {
                int ks = swz8_f<DSwz>(r_a, k0);
                uint2 av = *reinterpret_cast<const uint2*>(Qw_hi + r_a * D + ks); uint32_t ah[2] = {av.x, av.y};
                #pragma unroll
                for (int nt = 0; nt < NTiles; ++nt) {
                    int pr = nt * 16 + c_b_rc, ps = pr * D + swz8_f<DSwz>(pr, k0);
                    uint2 bv = *reinterpret_cast<const uint2*>(P_hi_s + ps); uint32_t bh[2] = {bv.x, bv.y};
                    v151_mma_rc(S[nt], ah, bh, S[nt]);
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
        m_run0 = fmaxf(m_run0, __shfl_xor_sync(0xffffffffu, m_run0, 2)); m_run0 = fmaxf(m_run0, __shfl_xor_sync(0xffffffffu, m_run0, 8));
        m_run1 = fmaxf(m_run1, __shfl_xor_sync(0xffffffffu, m_run1, 2)); m_run1 = fmaxf(m_run1, __shfl_xor_sync(0xffffffffu, m_run1, 8));
    }
    float O[DTiles][8];
    #pragma unroll
    for (int di = 0; di < DTiles; ++di) for (int e = 0; e < 8; ++e) O[di][e] = 0.0f;
    double l0 = 0.0, l1 = 0.0;
    const int num_tiles = (N + BN - 1) / BN;
    const int full_tiles = N / BN;
    for (int t_idx = 0; t_idx < num_tiles; ++t_idx) {
        const int j0 = t_idx * BN;
        for (int idx = tid; idx < BN * DVecs; idx += 128) {
            int r = idx / DVecs, c = (idx % DVecs) * 8, gk = j0 + r, dst = r * D + swz8_f<DSwz>(r, c);
            if (gk < N) {
                *reinterpret_cast<int4*>(P_hi_s + dst) = *reinterpret_cast<const int4*>(P_hi + long(gk) * D + c);
                *reinterpret_cast<int4*>(P_lo_s + dst) = *reinterpret_cast<const int4*>(P_lo + long(gk) * D + c);
            } else {
                int4 z = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(P_hi_s + dst) = z;
                *reinterpret_cast<int4*>(P_lo_s + dst) = z;
            }
        }
        __syncthreads();
        if (t_idx < full_tiles) {
            v152_flash_tile_step<D, BN, MaxCands, true, FusedExp>(
                Qw_hi, Qw_lo_t, P_hi_s, P_lo_s, indices, overflow_flag,
                gr0, gr1, j0, N, r_a, c_b_rc, c0_in, n_off, t, h, lane, is_r1, is_n8,
                scale_l2e, dist_unscaled, tail_scale, m_run0, m_run1, l0, l1, cnt0, cnt1, O);
        } else {
            v152_flash_tile_step<D, BN, MaxCands, false, FusedExp>(
                Qw_hi, Qw_lo_t, P_hi_s, P_lo_s, indices, overflow_flag,
                gr0, gr1, j0, N, r_a, c_b_rc, c0_in, n_off, t, h, lane, is_r1, is_n8,
                scale_l2e, dist_unscaled, tail_scale, m_run0, m_run1, l0, l1, cnt0, cnt1, O);
        }
        __syncthreads();
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2); l0 += __shfl_xor_sync(0xffffffffu, l0, 8);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2); l1 += __shfl_xor_sync(0xffffffffu, l1, 8);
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

// -------------------- Stencil v152 (V152_R64_unroll: inner unroll + sat1e6 + reduced_sine_1e6) --------------------
__device__ __forceinline__ float v152_reduced_sine_1e6(float value) {
    if (fabsf(value) <= 1.0e6f) {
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

__device__ __forceinline__ float v152_advance_slow_sat1e6(float center, float neighbors, float dt) {
    const float laplacian = fmaf(-4.0f, center, neighbors);
    const float magnitude = fabsf(center);
    float hyperbolic;
    if (magnitude > 9.5f) {
        hyperbolic = copysignf(1.0f, center);
    } else {
        const float decay = __expf(-2.0f * magnitude);
        float rcp; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp) : "f"(1.0f + decay));
        hyperbolic = copysignf((1.0f - decay) * rcp, center);
    }
    const float sine = magnitude < 3.0f ? __sinf(center) : v152_reduced_sine_1e6(center);
    const float reaction = fmaf(-0.1f, hyperbolic, 0.05f * sine);
    return fmaf(dt, fmaf(0.2f, laplacian, reaction), center);
}

__device__ __forceinline__ float v155_reduced_sine_f32(float value) {
    const float periods = rintf(value * 0.15915494309189535f);
    float reduced = fmaf(-periods, 6.28125f, value);
    reduced = fmaf(-periods, 0.00193500518798828125f, reduced);
    reduced = fmaf(-periods, 3.019915982e-7f, reduced);
    return __sinf(reduced);
}

__device__ __forceinline__ float v155_advance_slow_f32(float center, float neighbors, float dt) {
    const float laplacian = fmaf(-4.0f, center, neighbors);
    const float magnitude = fabsf(center);
    float hyperbolic;
    if (magnitude > 9.5f) {
        hyperbolic = copysignf(1.0f, center);
    } else {
        const float decay = __expf(-2.0f * magnitude);
        float rcp; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp) : "f"(1.0f + decay));
        hyperbolic = copysignf((1.0f - decay) * rcp, center);
    }
    const float sine = magnitude < 3.0f ? __sinf(center) : v155_reduced_sine_f32(center);
    const float reaction = fmaf(-0.1f, hyperbolic, 0.05f * sine);
    return fmaf(dt, fmaf(0.2f, laplacian, reaction), center);
}

__device__ __forceinline__ float v151_advance_deg44_rcp(
    float c, float nb, float a, float d0, float d1, float d2, float d3, float d4) {
    const float sq = c * c;
    float f = fmaf(d4, sq, d3);
    f = fmaf(f, sq, d2);
    f = fmaf(f, sq, d1);
    f = fmaf(f, sq, d0);
    float rcp; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rcp) : "f"(sq + 2.46740110027f));
    return fmaf(a, nb, c) + f * c * rcp;
}

__host__ __device__ __forceinline__ int v154_wrap_mod(int i, int n) {
    if (i < 0) i += n;
    if (i < 0) i += n;
    if (i >= n) i -= n;
    if (i >= n) i -= n;
    return i;
}

template <int Rows, int RowSlots, int Depth, int MinBlocks, bool UseMod = false>
__global__ void __launch_bounds__(32 * (Rows / RowSlots), MinBlocks)
stencil_v152_rcp(const float* __restrict__ in, float* __restrict__ out, int H, int W, int stride,
                 float dt, int start_row, int valid_rows, int* flag) {
    constexpr int WarpsY = Rows / RowSlots, TileRows = Rows - 2 * Depth;
    constexpr int HaloCols = (Depth + 3) & ~3, TileCols = 128 - 2 * HaloCols;
    __shared__ __align__(16) float4 bnd[2][2 * WarpsY][32];
    const int lane = threadIdx.x, ty = threadIdx.y, row_base = ty * RowSlots;
    const int first_row = int(blockIdx.y) * TileRows - Depth, first_col = int(blockIdx.x) * TileCols - HaloCols;
    const int base_col = first_col + lane * 4;
    const bool vl = (stride & 3) == 0 && base_col >= 0 && base_col + 3 < W;
    float centers[RowSlots][4]; unsigned int mx = 0;
    #pragma unroll
    for (int s = 0; s < RowSlots; ++s) {
        int r = row_base + s, raw_r = start_row + min(first_row + r, valid_rows + Depth - 1), sr = UseMod ? v154_wrap_mod(raw_r, H) : wrap_once(raw_r, H);
        const float* src = in + long(sr) * stride;
        float4 v = vl ? *reinterpret_cast<const float4*>(src + base_col)
                      : make_float4(src[wrap_once(base_col, W)], src[wrap_once(base_col + 1, W)],
                                    src[wrap_once(base_col + 2, W)], src[wrap_once(base_col + 3, W)]);
        centers[s][0] = v.x; centers[s][1] = v.y; centers[s][2] = v.z; centers[s][3] = v.w;
        if (s == 0) bnd[0][2 * ty + 0][lane] = v;
        if (s == RowSlots - 1) bnd[0][2 * ty + 1][lane] = v;
        mx = max(mx, max(max(__float_as_uint(v.x) & 0x7fffffffu, __float_as_uint(v.y) & 0x7fffffffu),
                         max(__float_as_uint(v.z) & 0x7fffffffu, __float_as_uint(v.w) & 0x7fffffffu)));
    }
    if (mx > 0x41c00000u) { if (mx >= 0x7f800000u) atomicMax(flag, 1000000000); else atomicAdd(flag, 1); }
    const bool slow = __syncthreads_or(mx > 0x40000000u) != 0;
    const float a = 0.2f * dt, d4 = dt * -7.7371227143280728e-06f, d3 = dt * 0.00037071164219637065f;
    const float d2 = dt * -0.0068634235941243248f, d1 = dt * (0.011680331566007505f - 0.8f);
    const float d0 = dt * (-0.12336937445835726f - 0.8f * 2.46740110027f);
    if (!slow) {
        #pragma unroll
        for (int step = 1; step <= Depth; ++step) {
            if (!(row_base + RowSlots <= step || row_base >= Rows - step)) {
                const int sp = (step - 1) & 1, tp = step & 1;
                const float4 t4 = bnd[sp][ty > 0 ? 2 * ty - 1 : 0][lane];
                const float4 b4 = bnd[sp][ty + 1 < WarpsY ? 2 * ty + 2 : 2 * WarpsY - 1][lane];
                const float tv[4] = {t4.x, t4.y, t4.z, t4.w}, bv[4] = {b4.x, b4.y, b4.z, b4.w};
                float er[RowSlots], pl[RowSlots];
                #pragma unroll
                for (int s = 0; s < RowSlots; ++s) {
                    pl[s] = __shfl_up_sync(0xffffffffu, centers[s][3], 1);
                    er[s] = __shfl_down_sync(0xffffffffu, centers[s][0], 1);
                }
                #pragma unroll
                for (int col = 0; col < 4; ++col) {
                    float oc[RowSlots];
                    #pragma unroll
                    for (int s = 0; s < RowSlots; ++s) oc[s] = centers[s][col];
                    #pragma unroll
                    for (int s = 0; s < RowSlots; ++s) {
                        float up = s > 0 ? oc[s - 1] : tv[col], dn = s + 1 < RowSlots ? oc[s + 1] : bv[col];
                        float rt = col < 3 ? centers[s][col + 1] : er[s];
                        centers[s][col] = v151_advance_deg44_rcp(oc[s], up + dn + pl[s] + rt, a, d0, d1, d2, d3, d4);
                    }
                    #pragma unroll
                    for (int s = 0; s < RowSlots; ++s) pl[s] = oc[s];
                }
                if (step != Depth) {
                    bnd[tp][2 * ty + 0][lane] = make_float4(centers[0][0], centers[0][1], centers[0][2], centers[0][3]);
                    bnd[tp][2 * ty + 1][lane] = make_float4(centers[RowSlots - 1][0], centers[RowSlots - 1][1], centers[RowSlots - 1][2], centers[RowSlots - 1][3]);
                }
            }
            if (step != Depth) __syncthreads();
        }
    } else {
        #pragma unroll 1
        for (int step = 1; step <= Depth; ++step) {
            if (!(row_base + RowSlots <= step || row_base >= Rows - step)) {
                const int sp = (step - 1) & 1, tp = step & 1;
                const float4 t4 = bnd[sp][ty > 0 ? 2 * ty - 1 : 0][lane];
                const float4 b4 = bnd[sp][ty + 1 < WarpsY ? 2 * ty + 2 : 2 * WarpsY - 1][lane];
                const float tv[4] = {t4.x, t4.y, t4.z, t4.w}, bv[4] = {b4.x, b4.y, b4.z, b4.w};
                float er[RowSlots], pl[RowSlots];
                #pragma unroll
                for (int s = 0; s < RowSlots; ++s) {
                    pl[s] = __shfl_up_sync(0xffffffffu, centers[s][3], 1);
                    er[s] = __shfl_down_sync(0xffffffffu, centers[s][0], 1);
                }
                #pragma unroll
                for (int col = 0; col < 4; ++col) {
                    float oc[RowSlots];
                    #pragma unroll
                    for (int s = 0; s < RowSlots; ++s) oc[s] = centers[s][col];
                    #pragma unroll
                    for (int s = 0; s < RowSlots; ++s) {
                        float up = s > 0 ? oc[s - 1] : tv[col], dn = s + 1 < RowSlots ? oc[s + 1] : bv[col];
                        float rt = col < 3 ? centers[s][col + 1] : er[s];
                        centers[s][col] = fabsf(oc[s]) <= 2.0f
                            ? v151_advance_deg44_rcp(oc[s], up + dn + pl[s] + rt, a, d0, d1, d2, d3, d4)
                            : v152_advance_slow_sat1e6(oc[s], up + dn + pl[s] + rt, dt);
                    }
                    #pragma unroll
                    for (int s = 0; s < RowSlots; ++s) pl[s] = oc[s];
                }
                if (step != Depth) {
                    bnd[tp][2 * ty + 0][lane] = make_float4(centers[0][0], centers[0][1], centers[0][2], centers[0][3]);
                    bnd[tp][2 * ty + 1][lane] = make_float4(centers[RowSlots - 1][0], centers[RowSlots - 1][1], centers[RowSlots - 1][2], centers[RowSlots - 1][3]);
                }
            }
            if (step != Depth) __syncthreads();
        }
    }
    if (lane * 4 < HaloCols || lane * 4 + 3 >= 128 - HaloCols) return;
    const bool vs = (stride & 3) == 0 && base_col + 3 < W; unsigned int omx = 0;
    #pragma unroll
    for (int s = 0; s < RowSlots; ++s) {
        int r = row_base + s;
        if (r >= Depth && r < Rows - Depth && first_row + r < valid_rows) {
            int raw_o = first_row + r + start_row, orow = UseMod ? v154_wrap_mod(raw_o, H) : wrap_once(raw_o, H); float* dst = out + long(orow) * stride;
            float4 v = make_float4(centers[s][0], centers[s][1], centers[s][2], centers[s][3]);
            if (vs) *reinterpret_cast<float4*>(dst + base_col) = v;
            else for (int j = 0; j < 4; ++j) if (base_col + j < W) dst[base_col + j] = centers[s][j];
            omx = max(omx, max(max(__float_as_uint(v.x) & 0x7fffffffu, __float_as_uint(v.y) & 0x7fffffffu),
                               max(__float_as_uint(v.z) & 0x7fffffffu, __float_as_uint(v.w) & 0x7fffffffu)));
        }
    }
    if (omx > 0x41c00000u) { if (omx >= 0x7f800000u) atomicMax(flag, 1000000000); else atomicAdd(flag, 1); }
}

template <int Rows, int RowSlots, int Depth, int MinBlocks, bool UseMod = false>
__global__ void __launch_bounds__(32 * (Rows / RowSlots), MinBlocks)
stencil_v155_rcp(const float* __restrict__ in, float* __restrict__ out, int H, int W, int stride,
                 float dt, int start_row, int valid_rows, int* flag) {
    constexpr int WarpsY = Rows / RowSlots, TileRows = Rows - 2 * Depth;
    constexpr int HaloCols = (Depth + 3) & ~3, TileCols = 128 - 2 * HaloCols;
    __shared__ __align__(16) float4 bnd[2][2 * WarpsY][32];
    const int lane = threadIdx.x, ty = threadIdx.y, row_base = ty * RowSlots;
    const int first_row = int(blockIdx.y) * TileRows - Depth, first_col = int(blockIdx.x) * TileCols - HaloCols;
    const int base_col = first_col + lane * 4;
    const bool vl = (stride & 3) == 0 && base_col >= 0 && base_col + 3 < W;
    float centers[RowSlots][4]; unsigned int mx = 0;
    #pragma unroll
    for (int s = 0; s < RowSlots; ++s) {
        int r = row_base + s, raw_r = start_row + min(first_row + r, valid_rows + Depth - 1), sr = UseMod ? v154_wrap_mod(raw_r, H) : wrap_once(raw_r, H);
        const float* src = in + long(sr) * stride;
        float4 v = vl ? *reinterpret_cast<const float4*>(src + base_col)
                      : make_float4(src[wrap_once(base_col, W)], src[wrap_once(base_col + 1, W)],
                                    src[wrap_once(base_col + 2, W)], src[wrap_once(base_col + 3, W)]);
        centers[s][0] = v.x; centers[s][1] = v.y; centers[s][2] = v.z; centers[s][3] = v.w;
        if (s == 0) bnd[0][2 * ty + 0][lane] = v;
        if (s == RowSlots - 1) bnd[0][2 * ty + 1][lane] = v;
        mx = max(mx, max(max(__float_as_uint(v.x) & 0x7fffffffu, __float_as_uint(v.y) & 0x7fffffffu),
                         max(__float_as_uint(v.z) & 0x7fffffffu, __float_as_uint(v.w) & 0x7fffffffu)));
    }
    if (mx > 0x41c00000u) { if (mx > 0x49742400u) atomicMax(flag, 1000000000); else atomicAdd(flag, 1); }
    const bool slow = __syncthreads_or(mx > 0x40000000u) != 0;
    const float a = 0.2f * dt, d4 = dt * -7.7371227143280728e-06f, d3 = dt * 0.00037071164219637065f;
    const float d2 = dt * -0.0068634235941243248f, d1 = dt * (0.011680331566007505f - 0.8f);
    const float d0 = dt * (-0.12336937445835726f - 0.8f * 2.46740110027f);
    if (!slow) {
        #pragma unroll
        for (int step = 1; step <= Depth; ++step) {
            if (!(row_base + RowSlots <= step || row_base >= Rows - step)) {
                const int sp = (step - 1) & 1, tp = step & 1;
                const float4 t4 = bnd[sp][ty > 0 ? 2 * ty - 1 : 0][lane];
                const float4 b4 = bnd[sp][ty + 1 < WarpsY ? 2 * ty + 2 : 2 * WarpsY - 1][lane];
                const float tv[4] = {t4.x, t4.y, t4.z, t4.w}, bv[4] = {b4.x, b4.y, b4.z, b4.w};
                float er[RowSlots], pl[RowSlots];
                #pragma unroll
                for (int s = 0; s < RowSlots; ++s) {
                    pl[s] = __shfl_up_sync(0xffffffffu, centers[s][3], 1);
                    er[s] = __shfl_down_sync(0xffffffffu, centers[s][0], 1);
                }
                #pragma unroll
                for (int col = 0; col < 4; ++col) {
                    float oc[RowSlots];
                    #pragma unroll
                    for (int s = 0; s < RowSlots; ++s) oc[s] = centers[s][col];
                    #pragma unroll
                    for (int s = 0; s < RowSlots; ++s) {
                        float up = s > 0 ? oc[s - 1] : tv[col], dn = s + 1 < RowSlots ? oc[s + 1] : bv[col];
                        float rt = col < 3 ? centers[s][col + 1] : er[s];
                        centers[s][col] = v151_advance_deg44_rcp(oc[s], up + dn + pl[s] + rt, a, d0, d1, d2, d3, d4);
                    }
                    #pragma unroll
                    for (int s = 0; s < RowSlots; ++s) pl[s] = oc[s];
                }
                if (step != Depth) {
                    bnd[tp][2 * ty + 0][lane] = make_float4(centers[0][0], centers[0][1], centers[0][2], centers[0][3]);
                    bnd[tp][2 * ty + 1][lane] = make_float4(centers[RowSlots - 1][0], centers[RowSlots - 1][1], centers[RowSlots - 1][2], centers[RowSlots - 1][3]);
                }
            }
            if (step != Depth) __syncthreads();
        }
    } else {
        #pragma unroll 1
        for (int step = 1; step <= Depth; ++step) {
            if (!(row_base + RowSlots <= step || row_base >= Rows - step)) {
                const int sp = (step - 1) & 1, tp = step & 1;
                const float4 t4 = bnd[sp][ty > 0 ? 2 * ty - 1 : 0][lane];
                const float4 b4 = bnd[sp][ty + 1 < WarpsY ? 2 * ty + 2 : 2 * WarpsY - 1][lane];
                const float tv[4] = {t4.x, t4.y, t4.z, t4.w}, bv[4] = {b4.x, b4.y, b4.z, b4.w};
                float er[RowSlots], pl[RowSlots];
                unsigned int wmx = 0;
                #pragma unroll
                for (int s = 0; s < RowSlots; ++s) {
                    pl[s] = __shfl_up_sync(0xffffffffu, centers[s][3], 1);
                    er[s] = __shfl_down_sync(0xffffffffu, centers[s][0], 1);
                    wmx = max(wmx, max(max(__float_as_uint(centers[s][0]) & 0x7fffffffu, __float_as_uint(centers[s][1]) & 0x7fffffffu),
                                       max(__float_as_uint(centers[s][2]) & 0x7fffffffu, __float_as_uint(centers[s][3]) & 0x7fffffffu)));
                }
                const bool warp_slow = __any_sync(0xffffffffu, wmx > 0x40000000u) != 0;
                if (!warp_slow) {
                    #pragma unroll
                    for (int col = 0; col < 4; ++col) {
                        float oc[RowSlots];
                        #pragma unroll
                        for (int s = 0; s < RowSlots; ++s) oc[s] = centers[s][col];
                        #pragma unroll
                        for (int s = 0; s < RowSlots; ++s) {
                            float up = s > 0 ? oc[s - 1] : tv[col], dn = s + 1 < RowSlots ? oc[s + 1] : bv[col];
                            float rt = col < 3 ? centers[s][col + 1] : er[s];
                            centers[s][col] = v151_advance_deg44_rcp(oc[s], up + dn + pl[s] + rt, a, d0, d1, d2, d3, d4);
                        }
                        #pragma unroll
                        for (int s = 0; s < RowSlots; ++s) pl[s] = oc[s];
                    }
                } else {
                    #pragma unroll
                    for (int col = 0; col < 4; ++col) {
                        float oc[RowSlots];
                        #pragma unroll
                        for (int s = 0; s < RowSlots; ++s) oc[s] = centers[s][col];
                        #pragma unroll
                        for (int s = 0; s < RowSlots; ++s) {
                            float up = s > 0 ? oc[s - 1] : tv[col], dn = s + 1 < RowSlots ? oc[s + 1] : bv[col];
                            float rt = col < 3 ? centers[s][col + 1] : er[s];
                            centers[s][col] = fabsf(oc[s]) <= 2.0f
                                ? v151_advance_deg44_rcp(oc[s], up + dn + pl[s] + rt, a, d0, d1, d2, d3, d4)
                                : v155_advance_slow_f32(oc[s], up + dn + pl[s] + rt, dt);
                        }
                        #pragma unroll
                        for (int s = 0; s < RowSlots; ++s) pl[s] = oc[s];
                    }
                }
                if (step != Depth) {
                    bnd[tp][2 * ty + 0][lane] = make_float4(centers[0][0], centers[0][1], centers[0][2], centers[0][3]);
                    bnd[tp][2 * ty + 1][lane] = make_float4(centers[RowSlots - 1][0], centers[RowSlots - 1][1], centers[RowSlots - 1][2], centers[RowSlots - 1][3]);
                }
            }
            if (step != Depth) __syncthreads();
        }
    }
    if (lane * 4 < HaloCols || lane * 4 + 3 >= 128 - HaloCols) return;
    const bool vs = (stride & 3) == 0 && base_col + 3 < W; unsigned int omx = 0;
    #pragma unroll
    for (int s = 0; s < RowSlots; ++s) {
        int r = row_base + s;
        if (r >= Depth && r < Rows - Depth && first_row + r < valid_rows) {
            int raw_o = first_row + r + start_row, orow = UseMod ? v154_wrap_mod(raw_o, H) : wrap_once(raw_o, H); float* dst = out + long(orow) * stride;
            float4 v = make_float4(centers[s][0], centers[s][1], centers[s][2], centers[s][3]);
            if (vs) *reinterpret_cast<float4*>(dst + base_col) = v;
            else for (int j = 0; j < 4; ++j) if (base_col + j < W) dst[base_col + j] = centers[s][j];
            omx = max(omx, max(max(__float_as_uint(v.x) & 0x7fffffffu, __float_as_uint(v.y) & 0x7fffffffu),
                               max(__float_as_uint(v.z) & 0x7fffffffu, __float_as_uint(v.w) & 0x7fffffffu)));
        }
    }
    if (omx > 0x41c00000u) { if (omx > 0x49742400u) atomicMax(flag, 1000000000); else atomicAdd(flag, 1); }
}

// Native FP64 Depth=5 temporal stencil for bench_attn (512x512, S=10 in 2 exact FP64 launches!)
__device__ __forceinline__ double v151_adv_fp64(double c, double nb, double dt) {
    if (fabs(c) <= 1.5) {
        static constexpr double kC[12] = { 5.87703784483254045e-08, -9.38410200621030721e-07, 7.00145369833032779e-06, -3.31743887241509766e-05, 1.16062205228552090e-04, -3.34982983498851152e-04, 8.72616728044596827e-04, -2.18174495280008818e-03, 5.38577588284599052e-03, -1.29165345623965030e-02, 2.49999938623535790e-02, -4.99999999522010158e-02 };
        const double t = c * c;
        double f = kC[0];
        #pragma unroll
        for (int i = 1; i < 12; ++i) f = fma(f, t, kC[i]);
        return fma(dt, fma(0.2, fma(-4.0, c, nb), f * c), c);
    }
    return c + dt * (0.2 * (nb - 4.0 * c) - 0.1 * tanh(c) + 0.05 * sin(c));
}

template <int Depth, int Cols, int Rows, int BlockRows>
__global__ void __launch_bounds__(Cols * BlockRows)
fp64_tile_steps_v151(const double* __restrict__ in, double* __restrict__ out, int H, int W, double dt) {
    constexpr int TileRows = Rows - 2 * Depth, TileCols = Cols - 2 * Depth;
    constexpr int Slots = Rows / BlockRows;
    __shared__ double fields[2][Cols * Rows];
    const int across = (W - 1) / TileCols + 1;
    const int first_row = (int(blockIdx.x) / across) * TileRows - Depth;
    const int first_col = (int(blockIdx.x) % across) * TileCols - Depth;
    const int col = threadIdx.x;
    const int scol = wrap_once(first_col + col, W);
    double centers[Slots];
    #pragma unroll
    for (int s = 0; s < Slots; ++s) {
        int r = threadIdx.y + BlockRows * s;
        centers[s] = in[long(wrap_once(first_row + r, H)) * W + scol];
        fields[0][r * Cols + col] = centers[s];
    }
    __syncthreads();
    #pragma unroll
    for (int step = 1; step <= Depth; ++step) {
        const double* src = fields[(step - 1) & 1];
        double* dst = fields[step & 1];
        #pragma unroll
        for (int s = 0; s < Slots; ++s) {
            int r = threadIdx.y + BlockRows * s;
            if (col >= step && col < Cols - step && r >= step && r < Rows - step) {
                int idx = r * Cols + col;
                double nb = src[idx - Cols] + src[idx + Cols] + src[idx - 1] + src[idx + 1];
                centers[s] = v151_adv_fp64(centers[s], nb, dt);
                if (step != Depth) dst[idx] = centers[s];
            }
        }
        if (step != Depth) __syncthreads();
    }
    #pragma unroll
    for (int s = 0; s < Slots; ++s) {
        int r = threadIdx.y + BlockRows * s;
        if (col >= Depth && col < Cols - Depth && r >= Depth && r < Rows - Depth
            && first_col + col < W && first_row + r < H) {
            out[long(wrap_once(first_row + r, H)) * W + first_col + col] = centers[s];
        }
    }
}

static inline cudaError_t launch_v152_d8_cfg(const float* in, float* out, int H, int W,
                                             float dt, int start, int rows, int* flag,
                                             cudaStream_t s, bool use_r48, bool use_mod = false,
                                             bool warp_fast = false) {
    const int stride = (W + 3) & ~3;
    if (warp_fast && !use_r48) {
        dim3 grd((W - 1) / 112 + 1, (rows - 1) / 48 + 1);
        if (use_mod) stencil_v155_rcp<64, 4, 8, 2, true><<<grd, dim3(32, 16), 0, s>>>(in, out, H, W, stride, dt, start, rows, flag);
        else         stencil_v155_rcp<64, 4, 8, 2, false><<<grd, dim3(32, 16), 0, s>>>(in, out, H, W, stride, dt, start, rows, flag);
    } else if (use_r48) {
        dim3 grd((W - 1) / 112 + 1, (rows - 1) / 32 + 1);
        if (use_mod) stencil_v152_rcp<48, 4, 8, 3, true><<<grd, dim3(32, 12), 0, s>>>(in, out, H, W, stride, dt, start, rows, flag);
        else         stencil_v152_rcp<48, 4, 8, 3, false><<<grd, dim3(32, 12), 0, s>>>(in, out, H, W, stride, dt, start, rows, flag);
    } else {
        dim3 grd((W - 1) / 112 + 1, (rows - 1) / 48 + 1);
        if (use_mod) stencil_v152_rcp<64, 4, 8, 2, true><<<grd, dim3(32, 16), 0, s>>>(in, out, H, W, stride, dt, start, rows, flag);
        else         stencil_v152_rcp<64, 4, 8, 2, false><<<grd, dim3(32, 16), 0, s>>>(in, out, H, W, stride, dt, start, rows, flag);
    }
    return cudaGetLastError();
}

// -------------------- Persistent C++ Fast-Path Engine (v152-sub12) --------------------
struct V152Config {
    bool prof = false;
    bool pdet = false;
    bool use_v7_128 = false;
    bool use_v7_96 = true;
    bool use_r48 = false;
    int diff_plan = 2;
    bool wf_diff = false;
    bool wf_hot = true;
    bool check_defer = true;
    bool pack24_diff = true;
    bool pack24_hot = false;
    bool pack24_nt = false;
    float dist128 = 6.5f;
    float dist96 = 5.5f;
    int cast_th_diff = 4;
    bool cast_nt_diff = false;
    void load_once() {
        auto ei = [](const char* n, int d) { const char* s = std::getenv(n); return s ? std::atoi(s) : d; };
        auto ef = [](const char* n, float d) { const char* s = std::getenv(n); return s ? static_cast<float>(std::atof(s)) : d; };
        prof = ei("LF_PROFILE", 0) != 0;
        pdet = ei("LF_PROF_DETAIL", 0) != 0;
        use_v7_128 = ei("LF_FLASH_V7_128", 0) != 0;
        use_v7_96 = ei("LF_FLASH_V7_96", 1) != 0;
        use_r48 = ei("LF_STENCIL_R48", 0) != 0;
        diff_plan = ei("LF_DIFF_PLAN", 2);
        wf_diff = ei("LF_WF_DIFF", 0) != 0;
        wf_hot = ei("LF_WF_HOT", 1) != 0;
        check_defer = ei("LF_CHK_DEFER", 1) != 0;
        pack24_diff = ei("LF_PACK24_DIFF", 1) != 0;
        pack24_hot = ei("LF_PACK24_HOT", 0) != 0;
        pack24_nt = ei("LF_PACK24_NT", 0) != 0;
        dist128 = ef("LF_DIST128", 6.5f);
        dist96 = ef("LF_DIST96", 5.5f);
        cast_th_diff = ei("LF_CAST_TH", 4);
        cast_nt_diff = ei("LF_CAST_NT", 0) != 0;
    }
};

struct V150AttnWs {
    int N = 0, D = 0, n_pad = 0, half_rows = 0, chunks = 8;
    float *p32 = nullptr, *gram32 = nullptr, *peaks = nullptr, *tail = nullptr;
    double *m64 = nullptr, *q64 = nullptr, *norms = nullptr, *totals = nullptr, *energy = nullptr;
    half *q_hi = nullptr, *q_lo_tiled = nullptr, *p_hi = nullptr, *p_lo = nullptr;
    int *valid = nullptr, *ovf = nullptr, *lengths = nullptr;
    unsigned short* indices = nullptr;
    cudaGraphExec_t prep_b_graph = nullptr;
    cudaGraphExec_t prep_a_core_graph = nullptr;
    cudaGraphExec_t check_graph = nullptr;

    void release() {
        if (prep_b_graph) { cudaGraphExecDestroy(prep_b_graph); prep_b_graph = nullptr; }
        if (prep_a_core_graph) { cudaGraphExecDestroy(prep_a_core_graph); prep_a_core_graph = nullptr; }
        if (check_graph) { cudaGraphExecDestroy(check_graph); check_graph = nullptr; }
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(p32); f(m64); f(q64); f(gram32); f(q_hi); f(q_lo_tiled); f(p_hi); f(p_lo);
        f(norms); f(valid); f(ovf); f(indices); f(lengths); f(totals); f(peaks); f(tail); f(energy);
    }
};

struct V150SmallAttnWs {
    int N = 0, D = 0;
    double *p64 = nullptr, *m64 = nullptr, *q64 = nullptr, *scores = nullptr, *energy = nullptr;
    cudaGraphExec_t graph = nullptr;
    void release() {
        if (graph) { cudaGraphExecDestroy(graph); graph = nullptr; }
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(p64); f(m64); f(q64); f(scores); f(energy);
    }
};

struct V150GridWs {
    int H = 0, W = 0, stride = 0;
    double *g64 = nullptr, *g64_buf = nullptr;
    float *a32 = nullptr, *b32 = nullptr;
    unsigned char* p24 = nullptr;
    int* flag = nullptr;
    void release() {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(g64); f(g64_buf); f(a32); f(b32); f(p24); f(flag);
    }
};

struct V150BandPlanKey {
    int H, W, S, N, plan_id;
    unsigned int dt_bits;
    bool is_small;
    const double* energy_ptr;
    const long* coords_ptr;
    bool operator==(const V150BandPlanKey& o) const {
        return H == o.H && W == o.W && S == o.S && N == o.N && plan_id == o.plan_id
            && dt_bits == o.dt_bits && is_small == o.is_small
            && (!is_small || (energy_ptr == o.energy_ptr && coords_ptr == o.coords_ptr));
    }
};

struct V150BandPlanCache {
    V150BandPlanKey key;
    std::vector<int> edges;
    std::vector<int> pf;
    std::vector<int> pl;
    bool rev_order = false;
    std::vector<cudaGraphExec_t> graphs;
    std::vector<int> flips;
    cudaGraphExec_t small_graph = nullptr;
    bool small_flip = false;
    void release() {
        for (auto g : graphs) if (g) cudaGraphExecDestroy(g);
        graphs.clear();
        if (small_graph) { cudaGraphExecDestroy(small_graph); small_graph = nullptr; }
    }
};

class V150Engine {
public:
    static constexpr int kMaxCands = 1024;
    static constexpr float kTailScale = 1048576.0f;
    static constexpr int kMaxBands = 16;

    V152Config cfg;
    cudaStream_t s_main = nullptr, s_up = nullptr, s_dn = nullptr, s_cap = nullptr, s_chk = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t ev_up[2] = {};
    cudaEvent_t ev_p_half[2] = {};
    cudaEvent_t ev_band_ready[kMaxBands] = {};
    cudaEvent_t ev_done[kMaxBands + 1] = {};
    cudaEvent_t ev_attn_done = nullptr, ev_m_ready = nullptr, ev_grid_ready = nullptr, ev_small_done = nullptr;
    cudaEvent_t ev_chk_done = nullptr;

    int* h_valid = nullptr;
    int* h_stflag = nullptr;
    double* h_M = nullptr; size_t cap_M = 0;
    long* h_coords = nullptr; size_t cap_co = 0;
    long* d_coords = nullptr; size_t cap_dco = 0;
    double* h_sP = nullptr; size_t cap_sP = 0;
    double* h_sM = nullptr; size_t cap_sM = 0;
    float* h_p_ring[2] = {}; size_t cap_p_ring = 0;
    float* h_g_ring[2] = {}; size_t cap_g_ring = 0;
    double* h_small_g64 = nullptr; size_t cap_small_g64 = 0;

    std::vector<V150AttnWs> attn_ws;
    std::vector<V150SmallAttnWs> small_ws;
    std::vector<V150GridWs> grid_ws;
    std::vector<V150BandPlanCache> band_plans;
    bool initialized = false;
    bool flash_v7_cfg[3] = {false, false, false};
    bool flash_v6_cfg[3] = {false, false, false};
    bool stencil_configured = false;

    cudaError_t init() {
        if (initialized) return cudaSuccess;
        cfg.load_once();
        lf_spin_warmup();
        cudaError_t st = cudaStreamCreateWithFlags(&s_main, cudaStreamNonBlocking); if (st) return st;
        st = cudaStreamCreateWithFlags(&s_up, cudaStreamNonBlocking); if (st) return st;
        st = cudaStreamCreateWithFlags(&s_dn, cudaStreamNonBlocking); if (st) return st;
        st = cudaStreamCreateWithFlags(&s_cap, cudaStreamNonBlocking); if (st) return st;
        st = cudaStreamCreateWithFlags(&s_chk, cudaStreamNonBlocking); if (st) return st;
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
        cublasSetMathMode(blas, CUBLAS_TENSOR_OP_MATH);
        cublasSetStream(blas, s_main);
        for (int i = 0; i < 2; ++i) { st = cudaEventCreateWithFlags(&ev_up[i], cudaEventDisableTiming); if (st) return st; }
        for (int i = 0; i < 2; ++i) { st = cudaEventCreateWithFlags(&ev_p_half[i], cudaEventDisableTiming); if (st) return st; }
        for (int i = 0; i < kMaxBands; ++i) { st = cudaEventCreateWithFlags(&ev_band_ready[i], cudaEventDisableTiming); if (st) return st; }
        for (int i = 0; i <= kMaxBands; ++i) { st = cudaEventCreateWithFlags(&ev_done[i], cudaEventDisableTiming); if (st) return st; }
        st = cudaEventCreateWithFlags(&ev_attn_done, cudaEventDisableTiming); if (st) return st;
        st = cudaEventCreateWithFlags(&ev_m_ready, cudaEventDisableTiming); if (st) return st;
        st = cudaEventCreateWithFlags(&ev_grid_ready, cudaEventDisableTiming); if (st) return st;
        st = cudaEventCreateWithFlags(&ev_small_done, cudaEventDisableTiming); if (st) return st;
        st = cudaEventCreateWithFlags(&ev_chk_done, cudaEventDisableTiming); if (st) return st;
        st = cudaMallocHost(&h_valid, sizeof(int)); if (st) return st;
        st = cudaMallocHost(&h_stflag, sizeof(int)); if (st) return st;
        initialized = true;
        return cudaSuccess;
    }

    ~V150Engine() {
        if (!initialized) return;
        for (auto& w : attn_ws) w.release();
        for (auto& w : small_ws) w.release();
        for (auto& w : grid_ws) w.release();
        for (auto& p : band_plans) p.release();
        auto fh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        fh(h_valid); fh(h_stflag); fh(h_M); fh(h_coords); fh(h_sP); fh(h_sM);
        fh(h_p_ring[0]); fh(h_p_ring[1]); fh(h_g_ring[0]); fh(h_g_ring[1]); fh(h_small_g64);
        if (d_coords) cudaFree(d_coords);
        for (int i = 0; i < 2; ++i) if (ev_up[i]) cudaEventDestroy(ev_up[i]);
        for (int i = 0; i < 2; ++i) if (ev_p_half[i]) cudaEventDestroy(ev_p_half[i]);
        for (int i = 0; i < kMaxBands; ++i) if (ev_band_ready[i]) cudaEventDestroy(ev_band_ready[i]);
        for (int i = 0; i <= kMaxBands; ++i) if (ev_done[i]) cudaEventDestroy(ev_done[i]);
        if (ev_attn_done) cudaEventDestroy(ev_attn_done);
        if (ev_m_ready) cudaEventDestroy(ev_m_ready);
        if (ev_grid_ready) cudaEventDestroy(ev_grid_ready);
        if (ev_small_done) cudaEventDestroy(ev_small_done);
        if (ev_chk_done) cudaEventDestroy(ev_chk_done);
        if (blas) cublasDestroy(blas);
        if (s_main) cudaStreamDestroy(s_main);
        if (s_up) cudaStreamDestroy(s_up);
        if (s_dn) cudaStreamDestroy(s_dn);
        if (s_cap) cudaStreamDestroy(s_cap);
        if (s_chk) cudaStreamDestroy(s_chk);
    }

    template <typename T>
    static cudaError_t ensure_host(T*& ptr, size_t& cap, size_t need) {
        if (need <= cap) return cudaSuccess;
        if (ptr) { cudaFreeHost(ptr); ptr = nullptr; cap = 0; }
        cudaError_t st = cudaMallocHost(reinterpret_cast<void**>(&ptr), need * sizeof(T));
        if (st) return st;
        cap = need;
        return cudaSuccess;
    }

    cudaError_t ensure_coords(size_t n_longs) {
        cudaError_t st = ensure_host(h_coords, cap_co, n_longs);
        if (st) return st;
        if (n_longs > cap_dco) {
            if (d_coords) { cudaFree(d_coords); d_coords = nullptr; cap_dco = 0; }
            st = cudaMalloc(&d_coords, n_longs * sizeof(long));
            if (st) return st;
            cap_dco = n_longs;
        }
        return cudaSuccess;
    }

    cudaError_t ensure_p_ring(size_t elems) {
        if (elems <= cap_p_ring) return cudaSuccess;
        for (int i = 0; i < 2; ++i) if (h_p_ring[i]) { cudaFreeHost(h_p_ring[i]); h_p_ring[i] = nullptr; }
        cap_p_ring = 0;
        for (int i = 0; i < 2; ++i) {
            cudaError_t st = cudaMallocHost(reinterpret_cast<void**>(&h_p_ring[i]), elems * sizeof(float));
            if (st) return st;
        }
        cap_p_ring = elems;
        return cudaSuccess;
    }

    cudaError_t ensure_g_ring(size_t elems) {
        if (elems <= cap_g_ring) return cudaSuccess;
        for (int i = 0; i < 2; ++i) if (h_g_ring[i]) { cudaFreeHost(h_g_ring[i]); h_g_ring[i] = nullptr; }
        cap_g_ring = 0;
        for (int i = 0; i < 2; ++i) {
            cudaError_t st = cudaMallocHost(reinterpret_cast<void**>(&h_g_ring[i]), elems * sizeof(float));
            if (st) return st;
        }
        cap_g_ring = elems;
        return cudaSuccess;
    }

    void configure_stencil() {
        if (stencil_configured) return;
        cudaFuncSetAttribute(stencil_v152_rcp<64, 4, 8, 2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(stencil_v152_rcp<64, 4, 8, 2, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(stencil_v152_rcp<48, 4, 8, 3, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(stencil_v152_rcp<48, 4, 8, 3, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(stencil_v155_rcp<64, 4, 8, 2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(stencil_v155_rcp<64, 4, 8, 2, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        stencil_configured = true;
    }

    bool flash_v11_cfg[2] = {false, false};
    template <int D>
    cudaError_t launch_prep_range(V150AttnWs& w, int r0, int row_end, cudaStream_t stream) {
        const int blocks = ((row_end - r0) + 15) / 16;
        if (D == 128 || D == 96) {
            fused_prep_v11_kernel<D><<<blocks, 256, 0, stream>>>(
                w.p32, w.m64, w.q64, w.q_hi, reinterpret_cast<uint4*>(w.q_lo_tiled),
                w.p_hi, w.p_lo, w.norms, r0, row_end, w.N);
        } else {
            fused_prep_p32_kernel<D><<<blocks, 256, 0, stream>>>(
                w.p32, w.m64, w.q64, w.q_hi, w.q_lo_tiled, w.p_hi, w.p_lo, w.norms, r0, row_end, w.N);
        }
        return cudaGetLastError();
    }

    cudaError_t launch_prep_dispatch(V150AttnWs& w, int r0, int row_end, cudaStream_t stream) {
        if (w.D == 128) return launch_prep_range<128>(w, r0, row_end, stream);
        if (w.D == 96)  return launch_prep_range<96>(w, r0, row_end, stream);
        return launch_prep_range<64>(w, r0, row_end, stream);
    }

    template <int D, int Presample>
    cudaError_t launch_flash_only(V150AttnWs& w, int slot_idx, float dist, bool use_v7, cudaStream_t stream) {
        zero_flag_kernel<<<1, 1, 0, stream>>>(w.ovf);
        const float scale_f = 1.0f / sqrtf(static_cast<float>(D));
        const double scale_d = 1.0 / sqrt(static_cast<double>(D));
        if (use_v7) {
            constexpr size_t smem = sizeof(half) * (128 * D + 2 * 2 * 64 * D);
            if (!flash_v7_cfg[slot_idx]) {
                cudaError_t st = cudaFuncSetAttribute(flash_v7_db128<D, 64, Presample, kMaxCands, true>,
                                                      cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
                if (st) return st;
                cudaFuncSetAttribute(flash_v7_db128<D, 64, Presample, kMaxCands, true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                flash_v7_cfg[slot_idx] = true;
            }
            const int blocks = (w.N + 127) / 128;
            flash_v7_db128<D, 64, Presample, kMaxCands, true><<<blocks, 256, smem, stream>>>(
                w.q_hi, w.q_lo_tiled, w.p_hi, w.p_lo, w.indices, w.lengths, w.totals, w.peaks,
                w.tail, w.ovf, w.N, scale_f, dist, kTailScale);
        } else {
            constexpr size_t smem = sizeof(half) * (64 * D + 2 * 64 * D);
            if (!flash_v6_cfg[slot_idx]) {
                cudaError_t st = cudaFuncSetAttribute(flash_v6b_nw1<D, 64, Presample, kMaxCands, 2, true>,
                                                      cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
                if (st) return st;
                cudaFuncSetAttribute(flash_v6b_nw1<D, 64, Presample, kMaxCands, 2, true>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
                flash_v6_cfg[slot_idx] = true;
            }
            const int blocks = (w.N + 63) / 64;
            flash_v6b_nw1<D, 64, Presample, kMaxCands, 2, true><<<blocks, 128, smem, stream>>>(
                w.q_hi, w.q_lo_tiled, w.p_hi, w.p_lo, w.indices, w.lengths, w.totals, w.peaks,
                w.tail, w.ovf, w.N, scale_f, dist, kTailScale);
        }
        refine_v5_prod<D, 4, kMaxCands><<<w.N, 128, 0, stream>>>(
            w.q64, w.p32, w.indices, w.lengths, w.totals, w.peaks, w.tail, w.energy, scale_d);
        return cudaGetLastError();
    }

    cudaError_t launch_check_only(V150AttnWs& w, cudaStream_t stream) {
        const float af = 1.0f, bf = 0.0f;
        cublasSetStream(blas, stream);
        cublasStatus_t bs = cublasGemmEx(
            blas, CUBLAS_OP_N, CUBLAS_OP_T, w.D, w.D, w.N,
            &af, w.p_hi, CUDA_R_16F, w.D, w.p_hi, CUDA_R_16F, w.D,
            &bf, w.gram32, CUDA_R_32F, w.D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (bs != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
        check_inputs_f32<<<1, 256, 0, stream>>>(w.norms, w.gram32, w.N, w.D, w.valid);
        apply_ovf_gate_kernel<<<1, 1, 0, stream>>>(w.ovf, w.valid);
        return cudaGetLastError();
    }

    template <int D, int Presample, bool DoubleBuf, bool QloInSmem>
    cudaError_t launch_flash_v11(V150AttnWs& w, int slot_idx, float dist, cudaStream_t stream) {
        zero_flag_kernel<<<1, 1, 0, stream>>>(w.ovf);
        const float scale_f = 1.0f / sqrtf(static_cast<float>(D));
        const double scale_d = 1.0 / sqrt(static_cast<double>(D));
        constexpr size_t smem = sizeof(half) * (128 * D + (QloInSmem ? 128 * D : 0) + (DoubleBuf ? 2 : 1) * 2 * 64 * D);
        auto fn = flash_v11_kernel<D, 128, 64, Presample, kMaxCands, false, DoubleBuf, true, QloInSmem, 1>;
        if (!flash_v11_cfg[slot_idx]) {
            cudaError_t st = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
            if (st) return st;
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            flash_v11_cfg[slot_idx] = true;
        }
        const int blocks = (w.N + 127) / 128;
        fn<<<blocks, 256, smem, stream>>>(
            w.q_hi, reinterpret_cast<const uint4*>(w.q_lo_tiled), w.p_hi, w.p_lo,
            w.indices, w.lengths, w.totals, w.peaks, w.tail, w.ovf, w.N, scale_f, dist, kTailScale);
        refine_v5_prod<D, 4, kMaxCands><<<w.N, 128, 0, stream>>>(
            w.q64, w.p32, w.indices, w.lengths, w.totals, w.peaks, w.tail, w.energy, scale_d);
        return cudaGetLastError();
    }

    cudaError_t launch_core_dispatch(V150AttnWs& w, cudaStream_t stream) {
        if (w.D == 128) return launch_flash_v11<128, 12, false, true>(w, 0, cfg.dist128, stream);
        if (w.D == 96)  return launch_flash_v11<96,  12, true,  false>(w, 1, cfg.dist96, stream);
        if (w.D == 64)  return launch_flash_only<64, 4>(w, 2, 5.5f, false, stream);
        return cudaErrorInvalidValue;
    }

    cudaError_t get_attn_ws(int N, int D, V150AttnWs** out) {
        for (auto& w : attn_ws) {
            if (w.N == N && w.D == D) { *out = &w; return cudaSuccess; }
        }
        if (attn_ws.size() >= 4) { attn_ws.front().release(); attn_ws.erase(attn_ws.begin()); }
        V150AttnWs w;
        w.N = N; w.D = D; w.n_pad = ((N + 15) / 16) * 16;
        w.chunks = (N >= 8192 && D >= 128) ? 8 : 4;
        const int chunk_rows = ((N + w.chunks - 1) / w.chunks + 15) & ~15;
        w.half_rows = std::min(N, (w.chunks / 2) * std::max(16, chunk_rows));
        const long ND = static_cast<long>(N) * D;
        const long ND_pad = static_cast<long>(w.n_pad) * D;
        cudaError_t st = cudaSuccess;
        if ((st = cudaMalloc(&w.p32, ND * sizeof(float)))) return st;
        if ((st = cudaMalloc(&w.m64, static_cast<long>(D) * D * sizeof(double)))) return st;
        if ((st = cudaMalloc(&w.q64, ND * sizeof(double)))) return st;
        if ((st = cudaMalloc(&w.gram32, static_cast<long>(D) * D * sizeof(float)))) return st;
        if ((st = cudaMalloc(&w.q_hi, ND * sizeof(half)))) return st;
        if ((st = cudaMalloc(&w.q_lo_tiled, ND_pad * sizeof(half)))) return st;
        if ((st = cudaMalloc(&w.p_hi, ND * sizeof(half)))) return st;
        if ((st = cudaMalloc(&w.p_lo, ND * sizeof(half)))) return st;
        if ((st = cudaMalloc(&w.norms, N * sizeof(double)))) return st;
        if ((st = cudaMalloc(&w.valid, sizeof(int)))) return st;
        if ((st = cudaMalloc(&w.ovf, sizeof(int)))) return st;
        if ((st = cudaMalloc(&w.indices, static_cast<long>(N) * kMaxCands * sizeof(unsigned short)))) return st;
        if ((st = cudaMalloc(&w.lengths, N * sizeof(int)))) return st;
        if ((st = cudaMalloc(&w.totals, N * sizeof(double)))) return st;
        if ((st = cudaMalloc(&w.peaks, N * sizeof(float)))) return st;
        if ((st = cudaMalloc(&w.tail, ND * sizeof(float)))) return st;
        if ((st = cudaMalloc(&w.energy, N * sizeof(double)))) return st;

        cudaMemsetAsync(w.p32, 0, ND * sizeof(float), s_cap);
        cudaMemsetAsync(w.m64, 0, static_cast<long>(D) * D * sizeof(double), s_cap);
        cudaStreamSynchronize(s_cap);
        for (int i = 0; i < 2; ++i) {
            if (w.half_rows < N) {
                if ((st = launch_prep_dispatch(w, w.half_rows, w.n_pad, s_cap))) { w.release(); return st; }
            }
            if ((st = launch_prep_dispatch(w, 0, w.half_rows, s_cap))) { w.release(); return st; }
            if ((st = launch_core_dispatch(w, s_cap))) { w.release(); return st; }
            if ((st = launch_check_only(w, s_cap))) { w.release(); return st; }
        }
        cudaStreamSynchronize(s_cap);

        // Capture prep_b_graph (second half [half_rows, n_pad))
        if (w.half_rows < N) {
            if ((st = cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeThreadLocal)) == cudaSuccess) {
                st = launch_prep_dispatch(w, w.half_rows, w.n_pad, s_cap);
                cudaGraph_t g = nullptr;
                if (st == cudaSuccess) st = cudaStreamEndCapture(s_cap, &g);
                else { cudaGraph_t d = nullptr; if (cudaStreamEndCapture(s_cap, &d) == cudaSuccess && d) cudaGraphDestroy(d); }
                if (st == cudaSuccess && g) { st = cudaGraphInstantiate(&w.prep_b_graph, g, 0); cudaGraphDestroy(g); }
            }
            if (st) { cudaGetLastError(); w.prep_b_graph = nullptr; }
        }

        // Capture prep_a_core_graph (first half + zero_flag + Flash + refine)
        if ((st = cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeThreadLocal)) == cudaSuccess) {
            st = launch_prep_dispatch(w, 0, w.half_rows, s_cap);
            if (st == cudaSuccess) st = launch_core_dispatch(w, s_cap);
            cudaGraph_t g = nullptr;
            if (st == cudaSuccess) st = cudaStreamEndCapture(s_cap, &g);
            else { cudaGraph_t d = nullptr; if (cudaStreamEndCapture(s_cap, &d) == cudaSuccess && d) cudaGraphDestroy(d); }
            if (st == cudaSuccess && g) { st = cudaGraphInstantiate(&w.prep_a_core_graph, g, 0); cudaGraphDestroy(g); }
        }
        if (st) { cudaGetLastError(); w.prep_a_core_graph = nullptr; }

        // Capture check_graph (gram32 + check_inputs_f32 + apply_ovf_gate_kernel)
        if ((st = cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeThreadLocal)) == cudaSuccess) {
            st = launch_check_only(w, s_cap);
            cudaGraph_t g = nullptr;
            if (st == cudaSuccess) st = cudaStreamEndCapture(s_cap, &g);
            else { cudaGraph_t d = nullptr; if (cudaStreamEndCapture(s_cap, &d) == cudaSuccess && d) cudaGraphDestroy(d); }
            if (st == cudaSuccess && g) { st = cudaGraphInstantiate(&w.check_graph, g, 0); cudaGraphDestroy(g); }
        }
        cublasSetStream(blas, s_main);
        if (st) { cudaGetLastError(); w.check_graph = nullptr; }

        attn_ws.push_back(w);
        *out = &attn_ws.back();
        return cudaSuccess;
    }

    cudaError_t get_small_attn_ws(int N, int D, V150SmallAttnWs** out) {
        for (auto& w : small_ws) {
            if (w.N == N && w.D == D) { *out = &w; return cudaSuccess; }
        }
        if (small_ws.size() >= 4) { small_ws.front().release(); small_ws.erase(small_ws.begin()); }
        V150SmallAttnWs w;
        w.N = N; w.D = D;
        cudaError_t st = cudaSuccess;
        if ((st = cudaMalloc(&w.p64, static_cast<long>(N) * D * sizeof(double)))) return st;
        if ((st = cudaMalloc(&w.m64, static_cast<long>(D) * D * sizeof(double)))) return st;
        if ((st = cudaMalloc(&w.q64, static_cast<long>(N) * D * sizeof(double)))) return st;
        if ((st = cudaMalloc(&w.scores, static_cast<long>(N) * N * sizeof(double)))) return st;
        if ((st = cudaMalloc(&w.energy, N * sizeof(double)))) return st;

        auto run_sa = [&](cudaStream_t stream) -> cudaError_t {
            const double one = 1.0, zero = 0.0;
            cublasSetStream(blas, stream);
            if (cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, D, N, D,
                            &one, w.m64, D, w.p64, D, &zero, w.q64, D) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
            if (cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, N, D,
                            &one, w.p64, D, w.q64, D, &zero, w.scores, N) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
            const size_t shared = sizeof(double) * (static_cast<size_t>(N) + 128);
            small_attention_energy<<<N, 128, shared, stream>>>(w.scores, w.p64, w.energy, N, D, sqrt(static_cast<double>(D)));
            return cudaGetLastError();
        };
        cudaMemsetAsync(w.p64, 0, static_cast<long>(N) * D * sizeof(double), s_cap);
        cudaMemsetAsync(w.m64, 0, static_cast<long>(D) * D * sizeof(double), s_cap);
        cudaStreamSynchronize(s_cap);
        for (int i = 0; i < 2; ++i) if ((st = run_sa(s_cap))) { w.release(); return st; }
        cudaStreamSynchronize(s_cap);
        if ((st = cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeThreadLocal)) == cudaSuccess) {
            st = run_sa(s_cap);
            cudaGraph_t g = nullptr;
            if (st == cudaSuccess) st = cudaStreamEndCapture(s_cap, &g);
            else { cudaGraph_t d = nullptr; if (cudaStreamEndCapture(s_cap, &d) == cudaSuccess && d) cudaGraphDestroy(d); }
            if (st == cudaSuccess && g) { st = cudaGraphInstantiate(&w.graph, g, 0); cudaGraphDestroy(g); }
        }
        cublasSetStream(blas, s_main);
        if (st) { cudaGetLastError(); w.graph = nullptr; }

        small_ws.push_back(w);
        *out = &small_ws.back();
        return cudaSuccess;
    }

    cudaError_t get_grid_ws(int H, int W, bool need_fp64_buf, V150GridWs** out) {
        for (auto& w : grid_ws) {
            if (w.H == H && w.W == W) {
                if (need_fp64_buf && !w.g64_buf) {
                    cudaError_t st = cudaMalloc(&w.g64_buf, static_cast<long>(H) * W * sizeof(double));
                    if (st) return st;
                }
                if (!need_fp64_buf && !w.p24) {
                    const size_t p24_bytes = ((static_cast<size_t>(H) * W * 3ULL) + 15ULL) & ~15ULL;
                    cudaError_t st = cudaMalloc(&w.p24, p24_bytes);
                    if (st) return st;
                }
                *out = &w;
                return cudaSuccess;
            }
        }
        if (grid_ws.size() >= 4) { grid_ws.front().release(); grid_ws.erase(grid_ws.begin()); }
        V150GridWs w;
        w.H = H; w.W = W; w.stride = (W + 3) & ~3;
        const long pcells = static_cast<long>(H) * w.stride;
        cudaError_t st = cudaSuccess;
        if ((st = cudaMalloc(&w.g64, static_cast<long>(H) * W * sizeof(double)))) return st;
        if (need_fp64_buf && (st = cudaMalloc(&w.g64_buf, static_cast<long>(H) * W * sizeof(double)))) return st;
        if ((st = cudaMalloc(&w.a32, pcells * sizeof(float)))) return st;
        if ((st = cudaMalloc(&w.b32, pcells * sizeof(float)))) return st;
        if (!need_fp64_buf) {
            const size_t p24_bytes = ((static_cast<size_t>(H) * W * 3ULL) + 15ULL) & ~15ULL;
            if ((st = cudaMalloc(&w.p24, p24_bytes))) return st;
        }
        if ((st = cudaMalloc(&w.flag, sizeof(int)))) return st;
        grid_ws.push_back(w);
        *out = &grid_ws.back();
        return cudaSuccess;
    }

    cudaError_t get_band_plan(V150GridWs& gw, int S, double dt, int N, const double* energy,
                              bool is_small, bool warp_fast, V150BandPlanCache** out) {
        const float dt32 = static_cast<float>(dt);
        unsigned int dt_bits = 0;
        std::memcpy(&dt_bits, &dt32, sizeof(dt_bits));
        const int diff_plan = cfg.diff_plan;
        const bool use_r48 = cfg.use_r48;
        const int plan_id = (diff_plan << 2) | (use_r48 ? 2 : 0) | (warp_fast ? 1 : 0);
        V150BandPlanKey key{gw.H, gw.W, S, N, plan_id, dt_bits, is_small, energy, d_coords};
        for (auto& p : band_plans) {
            if (p.key == key) { *out = &p; return cudaSuccess; }
        }
        configure_stencil();
        if (band_plans.size() >= 16) { band_plans.front().release(); band_plans.erase(band_plans.begin()); }
        V150BandPlanCache pc;
        pc.key = key;
        if (is_small) {
            cudaError_t st = cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeThreadLocal);
            if (st) return st;
            if (N > 0) deposit_band<<<(N + 127) / 128, 128, 0, s_cap>>>(gw.g64, energy, d_coords, N, gw.W, 0, INT_MAX);
            double* in = gw.g64;
            double* outp = gw.g64_buf;
            constexpr int Dp = 5, Co = 42, Ro = 42, BR = 14;
            const int blocks = ((gw.W - 1) / (Co - 2 * Dp) + 1) * ((gw.H - 1) / (Ro - 2 * Dp) + 1);
            int launches = 0;
            for (int step = Dp; step <= S; step += Dp) {
                fp64_tile_steps_v151<Dp, Co, Ro, BR><<<blocks, dim3(Co, BR), 0, s_cap>>>(in, outp, gw.H, gw.W, dt);
                std::swap(in, outp);
                ++launches;
            }
            pc.small_flip = (launches & 1) != 0;
            cudaGraph_t g = nullptr;
            st = cudaStreamEndCapture(s_cap, &g);
            if (st) return st;
            st = cudaGraphInstantiate(&pc.small_graph, g, 0);
            cudaGraphDestroy(g);
            if (st) return st;
        } else {
            if (gw.H == 2048 && gw.W == 2048 && S == 160) {
                pc.rev_order = true;
                std::vector<int> widths = {384, 448, 448, 384, 384}; // rev_b5_384_448_448_384
                if (diff_plan == 1)      widths = {352, 576, 576, 544};
                else if (diff_plan == 2) widths = {368, 576, 576, 528};
                else if (diff_plan == 3) widths = {384, 576, 576, 512};
                else if (diff_plan == 4) widths = {336, 576, 576, 560};
                else if (diff_plan == 5) widths = {352, 624, 624, 448};
                else if (diff_plan == 6) widths = {336, 672, 672, 368};
                else if (diff_plan == 7) widths = {368, 672, 672, 336};
                if (pc.rev_order) {
                    int cur = gw.H;
                    pc.edges.push_back(0);
                    for (int wv : widths) { pc.pl.push_back(cur); pc.pf.push_back(cur - wv); cur -= wv; pc.edges.push_back(cur); }
                    std::reverse(pc.edges.begin(), pc.edges.end());
                }
            } else if (gw.H == 1511 && gw.W == 1523 && S == 80) {
                pc.rev_order = true;
                std::vector<int> widths = {528, 528, 455}; // rev_b3_528_528_455
                int cur = gw.H;
                pc.edges.push_back(0);
                for (int wv : widths) { pc.pl.push_back(cur); pc.pf.push_back(cur - wv); cur -= wv; pc.edges.push_back(cur); }
                std::reverse(pc.edges.begin(), pc.edges.end());
            } else {
                pc.rev_order = false;
                const int target_bands = std::min(8, std::max(2, (gw.H + 383) / 384));
                const int tile_rows = use_r48 ? 32 : 48;
                const int br = ((gw.H - 1) / (target_bands * tile_rows) + 1) * tile_rows;
                const int actual = (gw.H + br - 1) / br;
                const int initial = gw.H - br * (actual - 1);
                pc.edges.push_back(0);
                pc.edges.push_back(initial);
                for (int i = 1; i < actual; ++i) pc.edges.push_back(initial + i * br);
            }
            if (!pc.rev_order) {
                for (size_t i = 0; i + 1 < pc.edges.size(); ++i) {
                    pc.pf.push_back(pc.edges[i]);
                    pc.pl.push_back(pc.edges[i + 1]);
                }
            }
            const int nb = static_cast<int>(pc.pf.size());
            pc.graphs.resize(nb + 1, nullptr);
            pc.flips.resize(nb + 1, 0);
            auto emit_cvt = [&](const float* res, int sr, int nr) {
                sr = v154_wrap_mod(sr, gw.H);
                while (nr > 0) {
                    int take = std::min(nr, gw.H - sr);
                    long bc = static_cast<long>(gw.W) * take;
                    convert_band_to_double_padded<<<(bc + 255) / 256, 256, 0, s_cap>>>(
                        res + static_cast<long>(sr) * gw.stride, gw.g64 + static_cast<long>(sr) * gw.W, take, gw.W, gw.stride);
                    sr = (sr + take) % gw.H;
                    nr -= take;
                }
            };
            for (int band = 0; band <= nb; ++band) {
                const bool seam = band == nb;
                const int first = seam ? 0 : pc.pf[band];
                const int last = seam ? 0 : pc.pl[band];
                cudaError_t st = cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeThreadLocal);
                if (st) { pc.release(); return st; }
                float* in = gw.a32; float* outp = gw.b32; int fl = 0;
                for (int step = 8; step <= S; step += 8) {
                    int start, rows;
                    if (seam) { start = pc.rev_order ? (gw.H - step) : -step; rows = 2 * step; }
                    else if (!pc.rev_order) { start = std::max(step, first - step); rows = last - step - start; }
                    else { int top = first + step, bot = (band == 0) ? (last - step) : std::min(gw.H - step, last + step); start = top; rows = bot - top; }
                    if (rows <= 0) break;
                    launch_v152_d8_cfg(in, outp, gw.H, gw.W, dt32, start, rows, gw.flag, s_cap, use_r48, pc.rev_order, warp_fast);
                    std::swap(in, outp);
                    ++fl;
                }
                if (seam) {
                    emit_cvt(in, gw.H - S, S);
                    emit_cvt(in, 0, S);
                } else if (!pc.rev_order) {
                    const int row = std::max(S, first - S);
                    if (row < last - S) emit_cvt(in, row, last - S - row);
                } else {
                    const int r0 = first + S, r1 = (band == 0) ? (last - S) : std::min(gw.H - S, last + S);
                    if (r0 < r1) emit_cvt(in, r0, r1 - r0);
                }
                cudaGraph_t g = nullptr;
                st = cudaStreamEndCapture(s_cap, &g);
                if (st) { pc.release(); return st; }
                st = cudaGraphInstantiate(&pc.graphs[band], g, 0);
                cudaGraphDestroy(g);
                if (st) { pc.release(); return st; }
                pc.flips[band] = fl & 1;
            }
        }
        band_plans.push_back(pc);
        *out = &band_plans.back();
        return cudaSuccess;
    }

    cudaError_t run_chunked_attention(V150AttnWs& w, const double* P_host, const double* M_host) {
        const bool pdet = cfg.pdet;
        std::chrono::steady_clock::time_point tp0, tp1;
        double t_cast = 0.0, t_evsync = 0.0, t_h2d = 0.0, t_launch = 0.0;
        if (pdet) tp0 = std::chrono::steady_clock::now();

        const int N = w.N, D = w.D;
        // Proven Round 10 P upload winners:
        // D>=128 (bench_attn): REV B_then_A, nt=0, th=4, pf=1
        // D<=96  (bench_hot):  REV B_then_A, nt=1, th=2, pf=1
        const bool cast_nt = (D <= 96);
        const int cast_th = (D >= 128) ? 4 : 2;
        const int pf_p = 1;

        cudaError_t st = ensure_host(h_M, cap_M, static_cast<size_t>(D) * D);
        if (st) return st;
        std::memcpy(h_M, M_host, static_cast<size_t>(D) * D * sizeof(double));
        if ((st = cudaMemcpyAsync(w.m64, h_M, static_cast<size_t>(D) * D * sizeof(double),
                                  cudaMemcpyHostToDevice, s_up))) return st;
        if ((st = cudaEventRecord(ev_m_ready, s_up))) return st;
        if ((st = cudaStreamWaitEvent(s_main, ev_m_ready, 0))) return st;
        if (pdet) tp1 = std::chrono::steady_clock::now();

        const int chunk_rows = std::max(16, ((N + w.chunks - 1) / w.chunks + 15) & ~15);
        if ((st = ensure_p_ring(static_cast<size_t>(chunk_rows) * D))) return st;
        bool used[2] = {false, false};
        int c_idx = 0;

        auto upload_range_rev = [&](int range_begin, int range_end) -> cudaError_t {
            // Collect chunk starts in [range_begin, range_end) then iterate descending
            int starts[32]; int nch = 0;
            for (int r0 = range_begin; r0 < range_end; r0 += chunk_rows) {
                starts[nch++] = r0;
            }
            for (int k = nch - 1; k >= 0; --k) {
                const int r0 = starts[k];
                const int nr = std::min(chunk_rows, range_end - r0);
                const int slot = c_idx & 1;
                if (used[slot]) {
                    std::chrono::steady_clock::time_point ta;
                    if (pdet) ta = std::chrono::steady_clock::now();
                    cudaError_t es = cudaEventSynchronize(ev_up[slot]);
                    if (es) return es;
                    if (pdet) t_evsync += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
                }
                const long cells = static_cast<long>(nr) * D;
                const long off = static_cast<long>(r0) * D;
                std::chrono::steady_clock::time_point tc0, tc1, tc2;
                if (pdet) tc0 = std::chrono::steady_clock::now();
                if (cast_nt) lf_cast_d2f_l3_nt(P_host + off, h_p_ring[slot], cells, cast_th, pf_p);
                else lf_cast_d2f_l3(P_host + off, h_p_ring[slot], cells, cast_th, pf_p);
                if (pdet) tc1 = std::chrono::steady_clock::now();
                cudaError_t es = cudaMemcpyAsync(w.p32 + off, h_p_ring[slot], cells * sizeof(float),
                                                 cudaMemcpyHostToDevice, s_up);
                if (es) return es;
                if (pdet) {
                    tc2 = std::chrono::steady_clock::now();
                    t_cast += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
                    t_h2d += std::chrono::duration<double, std::milli>(tc2 - tc1).count();
                }
                if ((es = cudaEventRecord(ev_up[slot], s_up))) return es;
                used[slot] = true;
                ++c_idx;
            }
            return cudaSuccess;
        };

        // Half B first: [half_rows, N)
        if (w.half_rows < N) {
            if ((st = upload_range_rev(w.half_rows, N))) return st;
            if ((st = cudaEventRecord(ev_p_half[0], s_up))) return st;
            if ((st = cudaStreamWaitEvent(s_main, ev_p_half[0], 0))) return st;
            std::chrono::steady_clock::time_point tl0;
            if (pdet) tl0 = std::chrono::steady_clock::now();
            if (w.prep_b_graph) st = cudaGraphLaunch(w.prep_b_graph, s_main);
            else st = launch_prep_dispatch(w, w.half_rows, w.n_pad, s_main);
            if (pdet) t_launch += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
            if (st) return st;
        }
        // Half A second: [0, half_rows)
        if ((st = upload_range_rev(0, w.half_rows))) return st;
        if ((st = cudaEventRecord(ev_p_half[1], s_up))) return st;
        if ((st = cudaStreamWaitEvent(s_main, ev_p_half[1], 0))) return st;
        std::chrono::steady_clock::time_point tl1;
        if (pdet) tl1 = std::chrono::steady_clock::now();
        if (w.prep_a_core_graph) {
            st = cudaGraphLaunch(w.prep_a_core_graph, s_main);
        } else {
            st = launch_prep_dispatch(w, 0, w.half_rows, s_main);
            if (st == cudaSuccess) st = launch_core_dispatch(w, s_main);
        }
        if (pdet) t_launch += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl1).count();
        if (st) return st;
        if ((st = cudaEventRecord(ev_attn_done, s_main))) return st;
        // Run gram32 + check_inputs_f32 + apply_ovf_gate_kernel off critical path (after flash/refine finishes)
        if ((st = cudaStreamWaitEvent(s_chk, ev_attn_done, 0))) return st;
        if (w.check_graph) st = cudaGraphLaunch(w.check_graph, s_chk);
        else st = launch_check_only(w, s_chk);
        if (st) return st;
        if ((st = cudaEventRecord(ev_chk_done, s_chk))) return st;
        if (!cfg.check_defer) {
            if ((st = cudaStreamWaitEvent(s_dn, ev_chk_done, 0))) return st;
            st = cudaMemcpyAsync(h_valid, w.valid, sizeof(int), cudaMemcpyDeviceToHost, s_dn);
        }
        if (pdet) {
            fprintf(stderr, "  [DET attn %dx%d cpu=%d pb_g=%d pa_g=%d th=%d nt=%d] m=%.3f cast=%.3f evsync=%.3f h2d=%.3f launch=%.3f\n",
                    N, D, sched_getcpu(), w.prep_b_graph != nullptr, w.prep_a_core_graph != nullptr, cast_th, cast_nt ? 1 : 0,
                    std::chrono::duration<double, std::milli>(tp1 - tp0).count(), t_cast, t_evsync, t_h2d, t_launch);
        }
        return st;
    }

    cudaError_t finish_check_d2h(V150AttnWs& w) {
        if (!cfg.check_defer) return cudaSuccess;
        cudaError_t st = cudaStreamWaitEvent(s_dn, ev_chk_done, 0);
        if (st) return st;
        return cudaMemcpyAsync(h_valid, w.valid, sizeof(int), cudaMemcpyDeviceToHost, s_dn);
    }

    cudaError_t enqueue_band_d2h(V150GridWs& gw, V150BandPlanCache& pc,
                                 int band, int S, double* out_grid) {
        const int nb = static_cast<int>(pc.pf.size());
        const bool seam = band == nb;
        cudaError_t st = cudaSuccess;
        if (seam) {
            const long bcells = static_cast<long>(gw.W) * S;
            const long off = static_cast<long>(gw.H - S) * gw.W;
            if ((st = cudaEventRecord(ev_done[band], s_main))) return st;
            if ((st = cudaStreamWaitEvent(s_dn, ev_done[band], 0))) return st;
            if ((st = cudaMemcpyAsync(out_grid + off, gw.g64 + off, bcells * sizeof(double), cudaMemcpyDeviceToHost, s_dn))) return st;
            st = cudaMemcpyAsync(out_grid, gw.g64, bcells * sizeof(double), cudaMemcpyDeviceToHost, s_dn);
        } else {
            const int first = pc.pf[band], last = pc.pl[band];
            int r0, r1;
            if (!pc.rev_order) { r0 = std::max(S, first - S); r1 = last - S; }
            else { r0 = first + S; r1 = (band == 0) ? (last - S) : std::min(gw.H - S, last + S); }
            if (r0 < r1) {
                const int rows = r1 - r0;
                const long bcells = static_cast<long>(gw.W) * rows;
                const long off = static_cast<long>(r0) * gw.W;
                if ((st = cudaEventRecord(ev_done[band], s_main))) return st;
                if ((st = cudaStreamWaitEvent(s_dn, ev_done[band], 0))) return st;
                st = cudaMemcpyAsync(out_grid + off, gw.g64 + off, bcells * sizeof(double), cudaMemcpyDeviceToHost, s_dn);
            }
        }
        return st;
    }
};

static V150Engine& v150_engine() {
    static V150Engine eng;
    return eng;
}

static double v150_ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Regime 1: bench_attn (Flash v6b fusedExp + fused_prep + REV B_then_A + native FP64 small_grid_graph)
extern "C" int lf_solve_attn_fast(
    const double* P_host, const double* M_host, const double* grid_host, const long* coords_host,
    int N, int D, int H, int W, int S, double dt, double* out_grid, double* out_energy) {
    if (S <= 0 || S % 5 != 0 || (D != 64 && D != 96 && D != 128)) return 1;
    auto& e = v150_engine();
    cudaError_t st = e.init();
    if (st) return 2;
    const bool prof = e.cfg.prof;
    std::chrono::steady_clock::time_point t0, t1, t2, t3;
    if (prof) t0 = std::chrono::steady_clock::now();

    V150AttnWs* aw = nullptr; V150GridWs* gw = nullptr;
    if ((st = e.get_attn_ws(N, D, &aw))) return 2;
    if ((st = e.get_grid_ws(H, W, true, &gw))) return 2;
    if ((st = e.ensure_coords(static_cast<size_t>(N) * 2))) return 2;
    if ((st = e.ensure_host(e.h_small_g64, e.cap_small_g64, static_cast<size_t>(H) * W))) return 2;

    V150BandPlanCache* pc = nullptr;
    if ((st = e.get_band_plan(*gw, S, dt, N, aw->energy, true, false, &pc))) return 2;

    if ((st = e.run_chunked_attention(*aw, P_host, M_host))) return 2;
    if (prof) t1 = std::chrono::steady_clock::now();

    // Queue energy D2H right after ev_attn_done (before check_graph finishes!)
    if ((st = cudaStreamWaitEvent(e.s_dn, e.ev_attn_done, 0))) return 2;
    if ((st = cudaMemcpyAsync(out_energy, aw->energy, static_cast<size_t>(N) * sizeof(double),
                              cudaMemcpyDeviceToHost, e.s_dn))) return 2;
    std::memcpy(e.h_coords, coords_host, static_cast<size_t>(N) * 2 * sizeof(long));
    if ((st = cudaMemcpyAsync(e.d_coords, e.h_coords, static_cast<size_t>(N) * 2 * sizeof(long),
                              cudaMemcpyHostToDevice, e.s_up))) return 2;
    std::memcpy(e.h_small_g64, grid_host, static_cast<size_t>(H) * W * sizeof(double));
    if ((st = cudaMemcpyAsync(gw->g64, e.h_small_g64, static_cast<size_t>(H) * W * sizeof(double),
                              cudaMemcpyHostToDevice, e.s_up))) return 2;
    if ((st = cudaEventRecord(e.ev_grid_ready, e.s_up))) return 2;

    if ((st = cudaStreamWaitEvent(e.s_main, e.ev_grid_ready, 0))) return 2;
    if ((st = cudaGraphLaunch(pc->small_graph, e.s_main))) return 2;
    if ((st = cudaEventRecord(e.ev_small_done, e.s_main))) return 2;
    if ((st = cudaStreamWaitEvent(e.s_dn, e.ev_small_done, 0))) return 2;
    double* g_res = pc->small_flip ? gw->g64_buf : gw->g64;
    if ((st = cudaMemcpyAsync(out_grid, g_res, static_cast<size_t>(H) * W * sizeof(double),
                              cudaMemcpyDeviceToHost, e.s_dn))) return 2;
    if ((st = e.finish_check_d2h(*aw))) return 2;
    if (prof) t2 = std::chrono::steady_clock::now();
    if ((st = cudaStreamSynchronize(e.s_dn))) return 2;
    if (prof) {
        t3 = std::chrono::steady_clock::now();
        fprintf(stderr, "[PROF attn %dx%d %dx%d S=%d] p_up+attn_enq=%.3f g_up+enq=%.3f sync=%.3f tot=%.3f valid=%d\n",
                N, D, H, W, S, v150_ms(t0, t1), v150_ms(t1, t2), v150_ms(t2, t3), v150_ms(t0, t3), *e.h_valid);
    }
    return (*e.h_valid) ? 0 : 1;
}

// Regime 2: bench_hotspot (Flash v7 DB fusedExp + fused_prep + REV B_then_A nt=1 + unm_sym_b2_743)
extern "C" int lf_solve_hot_fast(
    const double* P_host, const double* M_host, const double* grid_host, const long* coords_host,
    int N, int D, int H, int W, int S, double dt, double* out_grid, double* out_energy) {
    if (S < 16 || S % 16 != 0 || (D != 64 && D != 96 && D != 128)) return 1;
    auto& e = v150_engine();
    cudaError_t st = e.init();
    if (st) return 2;
    const bool prof = e.cfg.prof;
    std::chrono::steady_clock::time_point t0, t1, t2, t3;
    if (prof) t0 = std::chrono::steady_clock::now();

    V150AttnWs* aw = nullptr; V150GridWs* gw = nullptr;
    if ((st = e.get_attn_ws(N, D, &aw))) return 2;
    if ((st = e.get_grid_ws(H, W, false, &gw))) return 2;
    if ((st = e.ensure_coords(static_cast<size_t>(N) * 2))) return 2;
    const int sub = (W >= 1800) ? 64 : 128;
    if ((st = e.ensure_g_ring(static_cast<size_t>(sub) * gw->stride))) return 2;

    V150BandPlanCache* pc = nullptr;
    if ((st = e.get_band_plan(*gw, S, dt, N, aw->energy, false, e.cfg.wf_hot, &pc))) return 2;
    const int nb = static_cast<int>(pc->pf.size());
    if (nb >= V150Engine::kMaxBands) return 1;

    if ((st = e.run_chunked_attention(*aw, P_host, M_host))) return 2;
    if (prof) t1 = std::chrono::steady_clock::now();

    if ((st = cudaStreamWaitEvent(e.s_dn, e.ev_attn_done, 0))) return 2;
    if ((st = cudaMemcpyAsync(out_energy, aw->energy, static_cast<size_t>(N) * sizeof(double),
                              cudaMemcpyDeviceToHost, e.s_dn))) return 2;
    if ((st = cudaMemsetAsync(gw->flag, 0, sizeof(int), e.s_main))) return 2;
    std::memcpy(e.h_coords, coords_host, static_cast<size_t>(N) * 2 * sizeof(long));
    if ((st = cudaMemcpyAsync(e.d_coords, e.h_coords, static_cast<size_t>(N) * 2 * sizeof(long),
                              cudaMemcpyHostToDevice, e.s_up))) return 2;

    bool used[2] = {false, false}; int ridx = 0;
    const bool use_p24 = e.cfg.pack24_hot && gw->p24 != nullptr;
    const int p24_nt = e.cfg.pack24_nt ? 1 : 0;
    for (int band = 0; band <= nb; ++band) {
        const bool seam = band == nb;
        const int first = seam ? 0 : pc->pf[band];
        const int last = seam ? 0 : pc->pl[band];
        if (!seam) {
            int sub_starts[64]; int nsub = 0;
            for (int r0 = 0; r0 < last - first; r0 += sub) sub_starts[nsub++] = r0;
            for (int si = nsub - 1; si >= 0; --si) {
                const int r0 = sub_starts[si];
                const int nr = std::min(sub, (last - first) - r0);
                const int slot = ridx++ & 1;
                if (used[slot] && (st = cudaEventSynchronize(e.ev_up[slot]))) return 2;
                const long off = static_cast<long>(first + r0) * W;
                const long poff = static_cast<long>(first + r0) * gw->stride;
                if (use_p24) {
                    const long ncells = static_cast<long>(nr) * W;
                    if (!lf_pack_grid_i24(grid_host + off, reinterpret_cast<unsigned char*>(e.h_g_ring[slot]),
                                          ncells, e.cfg.cast_th_diff, p24_nt)) {
                        cudaStreamSynchronize(e.s_up);
                        cudaStreamSynchronize(e.s_main);
                        cudaStreamSynchronize(e.s_dn);
                        return 1;
                    }
                    if ((st = cudaMemcpyAsync(gw->p24 + off * 3L, e.h_g_ring[slot],
                                              static_cast<size_t>(ncells) * 3ULL,
                                              cudaMemcpyHostToDevice, e.s_up))) return 2;
                } else {
                    lf_cast_d2f_rows_l3(grid_host + off, e.h_g_ring[slot], nr, W, gw->stride, 4, 0);
                    if ((st = cudaMemcpyAsync(gw->a32 + poff, e.h_g_ring[slot],
                                              static_cast<size_t>(nr) * gw->stride * sizeof(float),
                                              cudaMemcpyHostToDevice, e.s_up))) return 2;
                }
                if ((st = cudaEventRecord(e.ev_up[slot], e.s_up))) return 2;
                used[slot] = true;
            }
            if ((st = cudaEventRecord(e.ev_band_ready[band], e.s_up))) return 2;
            if ((st = cudaStreamWaitEvent(e.s_main, e.ev_band_ready[band], 0))) return 2;
            if (use_p24) {
                const long nquads = (static_cast<long>(last - first) * W + 3L) >> 2;
                unpack_i24_to_f32_band<<<static_cast<unsigned>((nquads > 0 ? nquads : 1) + 255L) / 256u + 1u, 256, 0, e.s_main>>>(
                    gw->p24, gw->a32, first, last - first, W, gw->stride);
                if ((st = cudaGetLastError())) return 2;
            }
            if (N > 0) {
                deposit_band_float<<<(N + 127) / 128, 128, 0, e.s_main>>>(
                    gw->a32, aw->energy, e.d_coords, N, gw->stride, first, last);
                if ((st = cudaGetLastError())) return 2;
            }
        }
        if ((st = cudaGraphLaunch(pc->graphs[band], e.s_main))) return 2;
        if ((st = e.enqueue_band_d2h(*gw, *pc, band, S, out_grid))) return 2;
    }
    if ((st = cudaEventRecord(e.ev_done[nb], e.s_main))) return 2;
    if ((st = cudaStreamWaitEvent(e.s_dn, e.ev_done[nb], 0))) return 2;
    if ((st = cudaMemcpyAsync(e.h_stflag, gw->flag, sizeof(int), cudaMemcpyDeviceToHost, e.s_dn))) return 2;
    if ((st = e.finish_check_d2h(*aw))) return 2;
    if (prof) t2 = std::chrono::steady_clock::now();
    if ((st = cudaStreamSynchronize(e.s_dn))) return 2;
    if (prof) {
        t3 = std::chrono::steady_clock::now();
        fprintf(stderr, "[PROF hot  %dx%d %dx%d S=%d nb=%d] p_up+attn_enq=%.3f g_up+enq=%.3f sync=%.3f tot=%.3f valid=%d flag=%d\n",
                N, D, H, W, S, nb, v150_ms(t0, t1), v150_ms(t1, t2), v150_ms(t2, t3), v150_ms(t0, t3), *e.h_valid, *e.h_stflag);
    }
    if (!(*e.h_valid)) return 1;
    if (*e.h_stflag > std::max(16384, (H * W) / 4)) return 1;
    return 0;
}

// Regime 3: bench_stencil / diffusion (captured small_attn_graph + unm_b5_384_384_448_448 V152_R64_unroll)
extern "C" int lf_solve_diff_fast(
    const double* P_host, const double* M_host, const double* grid_host, const long* coords_host,
    int N, int D, int H, int W, int S, double dt, double* out_grid, double* out_energy) {
    if (S < 16 || S % 16 != 0 || N <= 0 || N > 2048 || D <= 0 || D > 128) return 1;
    auto& e = v150_engine();
    cudaError_t st = e.init();
    if (st) return 2;
    const bool prof = e.cfg.prof;
    const bool pdet = e.cfg.pdet;
    std::chrono::steady_clock::time_point t0, t1, t2, t3;
    if (prof) t0 = std::chrono::steady_clock::now();

    V150SmallAttnWs* sw = nullptr; V150GridWs* gw = nullptr;
    if ((st = e.get_small_attn_ws(N, D, &sw))) return 2;
    if ((st = e.get_grid_ws(H, W, false, &gw))) return 2;
    if ((st = e.ensure_coords(static_cast<size_t>(N) * 2))) return 2;
    if ((st = e.ensure_host(e.h_sP, e.cap_sP, static_cast<size_t>(N) * D))) return 2;
    if ((st = e.ensure_host(e.h_sM, e.cap_sM, static_cast<size_t>(D) * D))) return 2;
    const int sub = (W >= 1800) ? 64 : 128;
    if ((st = e.ensure_g_ring(static_cast<size_t>(sub) * gw->stride))) return 2;

    V150BandPlanCache* pc = nullptr;
    if ((st = e.get_band_plan(*gw, S, dt, N, sw->energy, false, e.cfg.wf_diff, &pc))) return 2;
    const int nb = static_cast<int>(pc->pf.size());
    if (nb >= V150Engine::kMaxBands) return 1;

    std::memcpy(e.h_sP, P_host, static_cast<size_t>(N) * D * sizeof(double));
    std::memcpy(e.h_sM, M_host, static_cast<size_t>(D) * D * sizeof(double));
    std::memcpy(e.h_coords, coords_host, static_cast<size_t>(N) * 2 * sizeof(long));
    if ((st = cudaMemcpyAsync(e.d_coords, e.h_coords, static_cast<size_t>(N) * 2 * sizeof(long),
                              cudaMemcpyHostToDevice, e.s_main))) return 2;
    if (sw->graph) {
        if ((st = cudaMemcpyAsync(sw->p64, e.h_sP, static_cast<size_t>(N) * D * sizeof(double),
                                  cudaMemcpyHostToDevice, e.s_main))) return 2;
        if ((st = cudaMemcpyAsync(sw->m64, e.h_sM, static_cast<size_t>(D) * D * sizeof(double),
                                  cudaMemcpyHostToDevice, e.s_main))) return 2;
        if ((st = cudaGraphLaunch(sw->graph, e.s_main))) return 2;
    } else {
        int sa = lf_small_attention(e.h_sP, e.h_sM, sw->p64, sw->m64, sw->q64, sw->scores,
                                    sw->energy, N, D, sqrt(static_cast<double>(D)), e.blas, e.s_main);
        if (sa) return 2;
    }
    if ((st = cudaEventRecord(e.ev_attn_done, e.s_main))) return 2;
    if ((st = cudaStreamWaitEvent(e.s_dn, e.ev_attn_done, 0))) return 2;
    if ((st = cudaMemcpyAsync(out_energy, sw->energy, static_cast<size_t>(N) * sizeof(double),
                              cudaMemcpyDeviceToHost, e.s_dn))) return 2;
    if ((st = cudaMemsetAsync(gw->flag, 0, sizeof(int), e.s_main))) return 2;
    if (prof) t1 = std::chrono::steady_clock::now();

    const int cast_th = e.cfg.cast_th_diff;
    const bool cast_nt = e.cfg.cast_nt_diff;
    double t_cast = 0.0, t_evsync = 0.0, t_h2d = 0.0, t_graph = 0.0;
    double b_up[16] = {};

    bool used[2] = {false, false}; int ridx = 0;
    const bool use_p24 = e.cfg.pack24_diff && gw->p24 != nullptr;
    const int p24_nt = e.cfg.pack24_nt ? 1 : 0;
    for (int band = 0; band <= nb; ++band) {
        const bool seam = band == nb;
        const int first = seam ? 0 : pc->pf[band];
        const int last = seam ? 0 : pc->pl[band];
        if (!seam) {
            int sub_starts[64]; int nsub = 0;
            for (int r0 = 0; r0 < last - first; r0 += sub) sub_starts[nsub++] = r0;
            for (int si = nsub - 1; si >= 0; --si) {
                const int r0 = sub_starts[si];
                const int nr = std::min(sub, (last - first) - r0);
                const int slot = ridx++ & 1;
                if (used[slot]) {
                    std::chrono::steady_clock::time_point ta;
                    if (pdet) ta = std::chrono::steady_clock::now();
                    if ((st = cudaEventSynchronize(e.ev_up[slot]))) return 2;
                    if (pdet) t_evsync += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
                }
                const long off = static_cast<long>(first + r0) * W;
                const long poff = static_cast<long>(first + r0) * gw->stride;
                std::chrono::steady_clock::time_point tc0, tc1, tc2;
                if (pdet) tc0 = std::chrono::steady_clock::now();
                if (use_p24) {
                    const long ncells = static_cast<long>(nr) * W;
                    if (!lf_pack_grid_i24(grid_host + off, reinterpret_cast<unsigned char*>(e.h_g_ring[slot]),
                                          ncells, cast_th, p24_nt)) {
                        cudaStreamSynchronize(e.s_up);
                        cudaStreamSynchronize(e.s_main);
                        cudaStreamSynchronize(e.s_dn);
                        return 1;
                    }
                    if (pdet) tc1 = std::chrono::steady_clock::now();
                    if ((st = cudaMemcpyAsync(gw->p24 + off * 3L, e.h_g_ring[slot],
                                              static_cast<size_t>(ncells) * 3ULL,
                                              cudaMemcpyHostToDevice, e.s_up))) return 2;
                } else {
                    if (cast_nt) lf_cast_d2f_rows_l3_nt(grid_host + off, e.h_g_ring[slot], nr, W, gw->stride, cast_th, 0);
                    else lf_cast_d2f_rows_l3(grid_host + off, e.h_g_ring[slot], nr, W, gw->stride, cast_th, 0);
                    if (pdet) tc1 = std::chrono::steady_clock::now();
                    if ((st = cudaMemcpyAsync(gw->a32 + poff, e.h_g_ring[slot],
                                              static_cast<size_t>(nr) * gw->stride * sizeof(float),
                                              cudaMemcpyHostToDevice, e.s_up))) return 2;
                }
                if (pdet) {
                    tc2 = std::chrono::steady_clock::now();
                    t_cast += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
                    t_h2d += std::chrono::duration<double, std::milli>(tc2 - tc1).count();
                }
                if ((st = cudaEventRecord(e.ev_up[slot], e.s_up))) return 2;
                used[slot] = true;
            }
            if (pdet && band < 16) b_up[band] = v150_ms(t1, std::chrono::steady_clock::now());
            if ((st = cudaEventRecord(e.ev_band_ready[band], e.s_up))) return 2;
            if ((st = cudaStreamWaitEvent(e.s_main, e.ev_band_ready[band], 0))) return 2;
            if (use_p24) {
                const long nquads = (static_cast<long>(last - first) * W + 3L) >> 2;
                unpack_i24_to_f32_band<<<static_cast<unsigned>((nquads > 0 ? nquads : 1) + 255L) / 256u + 1u, 256, 0, e.s_main>>>(
                    gw->p24, gw->a32, first, last - first, W, gw->stride);
                if ((st = cudaGetLastError())) return 2;
            }
            deposit_band_float<<<(N + 127) / 128, 128, 0, e.s_main>>>(
                gw->a32, sw->energy, e.d_coords, N, gw->stride, first, last);
            if ((st = cudaGetLastError())) return 2;
        }
        std::chrono::steady_clock::time_point tg0;
        if (pdet) tg0 = std::chrono::steady_clock::now();
        if ((st = cudaGraphLaunch(pc->graphs[band], e.s_main))) return 2;
        if ((st = e.enqueue_band_d2h(*gw, *pc, band, S, out_grid))) return 2;
        if (pdet) t_graph += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
    }
    if ((st = cudaEventRecord(e.ev_done[nb], e.s_main))) return 2;
    if ((st = cudaStreamWaitEvent(e.s_dn, e.ev_done[nb], 0))) return 2;
    if ((st = cudaMemcpyAsync(e.h_stflag, gw->flag, sizeof(int), cudaMemcpyDeviceToHost, e.s_dn))) return 2;
    if (prof) t2 = std::chrono::steady_clock::now();
    if ((st = cudaStreamSynchronize(e.s_dn))) return 2;
    if (prof) {
        t3 = std::chrono::steady_clock::now();
        fprintf(stderr, "[PROF diff %dx%d %dx%d S=%d nb=%d] sa_enq=%.3f g_up+enq=%.3f sync=%.3f tot=%.3f flag=%d\n",
                N, D, H, W, S, nb, v150_ms(t0, t1), v150_ms(t1, t2), v150_ms(t2, t3), v150_ms(t0, t3), *e.h_stflag);
        if (pdet) {
            fprintf(stderr, "  [DET diff cpu=%d sw_g=%d th=%d nt=%d] cast=%.3f evsync=%.3f h2d=%.3f graph=%.3f b_up=",
                    sched_getcpu(), sw->graph != nullptr, cast_th, cast_nt ? 1 : 0, t_cast, t_evsync, t_h2d, t_graph);
            for (int b = 0; b < nb && b < 16; ++b) fprintf(stderr, "%.2f%s", b_up[b], b + 1 < nb ? "," : "\n");
        }
    }
    if (*e.h_stflag > std::max(16384, (H * W) / 4)) return 1;
    return 0;
}
