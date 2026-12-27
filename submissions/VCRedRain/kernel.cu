// LegacyFlow in CUDA.
// Device code first, host driver second. Kernels are extern "C" so their names stay unmangled.

// Stencil tile held in shared memory: kTileW x kTileH cells including the halo, two copies.
// Each tile advances kTimeBlock steps per load. All three can be overridden with -D for tuning.
#ifndef LF_TILE_H
#define LF_TILE_H 92
#endif
#ifndef LF_TIME_BLOCK
#define LF_TIME_BLOCK 8
#endif
constexpr int kTileW = 128, kTileH = LF_TILE_H, kTimeBlock = LF_TIME_BLOCK;
constexpr int kSegments = 8;  // threads per tile column
constexpr int kStencilShared = 2 * kTileW * kTileH * 4 + 16;
static_assert(kStencilShared <= 96 * 1024, "V100 allows 96 KB of shared memory per block");
static_assert(kTileH > 2 * kTimeBlock && kTileW > 2 * kTimeBlock, "tile has no core");

// Attention: rows of S per GEMM, columns per FP32 partial sum, log weight above which scores are refined.
#ifndef LF_ROW_CHUNK
#define LF_ROW_CHUNK 4096
#endif
#ifndef LF_COL_BLOCK
#define LF_COL_BLOCK 1024
#endif
constexpr int kRowChunk32 = LF_ROW_CHUNK, kColBlock = LF_COL_BLOCK;
#ifndef LF_REFINE
#define LF_REFINE -4.6f
#endif
constexpr float kRefine = LF_REFINE;
constexpr double kSumErr = 2.0, kScoreErr = 0.1;

constexpr int kFitCount = 6;
struct StencilCoef {
    float a;                // 0.2 dt
    float centre;           // -0.8 dt
    float r_tanh, r_sin;    // -0.1 dt, 0.05 dt
    float limit[kFitCount]; // |u| bound of each fit
    float q[kFitCount][10]; // dt * (polynomial - 0.8)
    int force_exact;
};

#ifdef __CUDACC__

// S holds one softmax row per column (length n). Subtract the row maximum and exponentiate.
// The normalisation is not done here: P carries an extra row of ones, so the next GEMM
// also produces the softmax denominator.
extern "C" __global__ void k_exp_rows(double* S, int n) {
    __shared__ double red[256];
    double* s = S + (size_t)blockIdx.x * n;
    const int t = threadIdx.x;
    double m = -1.7976931348623157e308;
    for (int j = t; j < n; j += 256) m = fmax(m, s[j]);
    red[t] = m;
    for (int h = 128; h > 0; h >>= 1) {
        __syncthreads();
        if (t < h) red[t] = fmax(red[t], red[t + h]);
    }
    __syncthreads();
    m = red[0];
    for (int j = t; j < n; j += 256) s[j] = exp(s[j] - m);
}

// U is (D+1) x m: rows 0..D-1 are unnormalised sums, row D is the softmax denominator.
extern "C" __global__ void k_energy(const double* U, double* energy, int D, int m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    const double* u = U + (size_t)i * (D + 1);
    const double inv = 1.0 / u[D];
    double e = 0.0;
    for (int d = 0; d < D; ++d) {
        const double v = u[d] * inv;
        e += v * v;
    }
    energy[i] = e;
}

// Atomic, so particles sharing a cell all count.
extern "C" __global__ void k_scatter(double* grid, const long long* coords, const double* energy, int n, int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    atomicAdd(&grid[coords[2 * i] * W + coords[2 * i + 1]], energy[i]);
}

extern "C" __global__ void k_step(const double* u, double* v, int H, int W, double dt) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= H || c >= W) return;
    const size_t row = (size_t)r * W;
    const double x = u[row + c];
    const double up = u[(size_t)(r ? r - 1 : H - 1) * W + c];
    const double down = u[(size_t)(r + 1 < H ? r + 1 : 0) * W + c];
    const double left = u[row + (c ? c - 1 : W - 1)];
    const double right = u[row + (c + 1 < W ? c + 1 : 0)];
    const double lap = up + down + left + right - 4.0 * x;
    v[row + c] = x + dt * (0.2 * lap - 0.1 * tanh(x) + 0.05 * sin(x));
}

// Grid in FP32 from here on. One owner particle per occupied cell gathers the FP64 sum of all
// deposits, so the cell is rounded only once however many particles share it.
extern "C" __global__ void k_owner(int* owner, const long long* coords, int n, int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicMin(&owner[coords[2 * i] * W + coords[2 * i + 1]], i);
}
extern "C" __global__ void k_gather(double* sum, const int* owner, const long long* coords, const double* energy, int n, int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&sum[owner[coords[2 * i] * W + coords[2 * i + 1]]], energy[i]);
}
extern "C" __global__ void k_deposit(float* grid, const double* sum, const int* owner, const long long* coords, int n, int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t cell = coords[2 * i] * W + coords[2 * i + 1];
    if (owner[cell] == i) grid[cell] = (float)((double)grid[cell] + sum[i]);
}

// One explicit Euler step: u + (a * neighbours + u * Q(u^2)). Keeping the increment separate
// from u matters: folding u into the product would add a biased rounding error every step.
template <int kTerms>
__device__ __forceinline__ float advance(float u, float neighbours, const StencilCoef& k, int fit) {
    const float z = u * u;
    float q = k.q[fit][kTerms - 1];
    for (int i = kTerms - 2; i >= 0; --i) q = fmaf(q, z, k.q[fit][i]);
    return u + fmaf(u, q, k.a * neighbours);
}
__device__ __forceinline__ float advance_exact(float u, float neighbours, const StencilCoef& k) {
    const float reaction = fmaf(k.r_tanh, tanhf(u), k.r_sin * sinf(u));
    return u + fmaf(k.centre, u, fmaf(k.a, neighbours, reaction));
}

// kTerms = 0 is the mixed variant for tiles that contain large values.
template <int kTerms, int kFit>
__device__ void run_tile(float* a, float* b, int x, int y0, int y1, int w, int h, int steps, const StencilCoef& k) {
    for (int s = 0; s < steps; ++s) {
        // The valid region shrinks by one cell per side and step.
        const int lo = max(y0, s + 1), hi = min(y1, h - 1 - s);
        if (x > s && x < w - 1 - s && lo < hi) {
            const float* p = a + lo * kTileW + x;
            float* o = b + lo * kTileW + x;
            float up = p[-kTileW], mid = p[0];
            for (int y = lo; y < hi; ++y, p += kTileW, o += kTileW) {
                const float down = p[kTileW];
                const float nb = (up + down) + (p[-1] + p[1]);
                if (kTerms > 0) {
                    *o = advance<(kTerms > 0 ? kTerms : 10)>(mid, nb, k, kFit);
                } else if (!k.force_exact && fabsf(mid) <= k.limit[kFitCount - 1]) {
                    *o = advance<10>(mid, nb, k, kFitCount - 1);
                } else {
                    *o = advance_exact(mid, nb, k);
                }
                up = mid;
                mid = down;
            }
        }
        __syncthreads();
        float* t = a;
        a = b;
        b = t;
    }
}

// Overlapped temporal blocking: load core + halo, take `steps` steps in shared memory, store the core.
extern "C" __global__ void k_tiles(const float* u, float* v, int H, int W, int core_h, int core_w, int steps, StencilCoef k) {
    extern __shared__ float shared[];
    float* a = shared;
    float* b = shared + kTileW * kTileH;
    unsigned* peak = (unsigned*)(shared + 2 * kTileW * kTileH);
    const int r0 = blockIdx.y * core_h, c0 = blockIdx.x * core_w;
    const int ch = min(core_h, H - r0), cw = min(core_w, W - c0);
    const int h = ch + 2 * steps, w = cw + 2 * steps;
    const int x = threadIdx.x % kTileW, seg = threadIdx.x / kTileW;
    const int rows = (h + kSegments - 1) / kSegments;
    const int y0 = seg * rows, y1 = min(y0 + rows, h);

    if (threadIdx.x == 0) *peak = 0;
    __syncthreads();
    // Double modulo because the halo can be wider than a small grid.
    const int col = ((c0 - steps + x) % W + W) % W;
    float big = 0.0f;
    if (x < w) {
        int row = ((r0 - steps + y0) % H + H) % H;
        for (int y = y0; y < y1; ++y) {
            const float value = u[(size_t)row * W + col];
            a[y * kTileW + x] = value;
            big = fmaxf(big, fabsf(value));
            if (++row == H) row = 0;
        }
    }
    atomicMax(peak, __float_as_uint(big));
    __syncthreads();
    big = __uint_as_float(*peak);
    __syncthreads();

    // |u| never grows for 0 <= dt <= 1, so the bound measured here holds for the whole block.
    if (k.force_exact || !(big <= k.limit[5])) run_tile<0, 0>(a, b, x, y0, y1, w, h, steps, k);
    else if (big <= k.limit[0]) run_tile<4, 0>(a, b, x, y0, y1, w, h, steps, k);
    else if (big <= k.limit[1]) run_tile<5, 1>(a, b, x, y0, y1, w, h, steps, k);
    else if (big <= k.limit[2]) run_tile<6, 2>(a, b, x, y0, y1, w, h, steps, k);
    else if (big <= k.limit[3]) run_tile<7, 3>(a, b, x, y0, y1, w, h, steps, k);
    else if (big <= k.limit[4]) run_tile<8, 4>(a, b, x, y0, y1, w, h, steps, k);
    else run_tile<10, 5>(a, b, x, y0, y1, w, h, steps, k);

    const float* result = (steps & 1) ? b : a;
    if (x >= steps && x < steps + cw)
        for (int y = max(y0, steps); y < min(y1, steps + ch); ++y)
            v[(size_t)(r0 + y - steps) * W + (c0 + x - steps)] = result[y * kTileW + x];
}

// ---- Mixed-precision attention -------------------------------------------------------------
// Softmax weight is concentrated: entries within e^kRefine of the row maximum are few but carry most
// of it. Those "head" entries are recomputed and summed entirely in FP64, then zeroed. The FP32 GEMM
// only sums the remaining tail, so its rounding error shrinks with the tail's share of the weight.
// k_energy32 estimates the error that is left and raises a flag if any row might miss the tolerance.

// p32 = P with a row of ones appended; also the largest squared particle norm.
extern "C" __global__ void k_pad(const double* p, float* p1, float* peak, int D, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* src = p + (size_t)i * D;
    float* dst = p1 + (size_t)i * (D + 1);
    float norm = 0.0f;
    for (int d = 0; d < D; ++d) {
        const float v = (float)src[d];
        dst[d] = v;
        norm += v * v;
    }
    dst[D] = 1.0f;
    atomicMax((unsigned*)peak, __float_as_uint(norm));
}
extern "C" __global__ void k_narrow(const double* src, float* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (float)src[i];
}

// One block per softmax row. `head` (D+1 per row, zeroed) receives the FP64 part of sum_j w_j [p_j | 1].
extern "C" __global__ void k_exp_rows32(float* S, double* head, const double* q, const double* p, int D, int n) {
    __shared__ float red[256];
    const int t = threadIdx.x;
    float* s = S + (size_t)blockIdx.x * n;
    const double* qi = q + (size_t)blockIdx.x * D;
    float m = -3.4e38f;
    for (int j = t; j < n; j += 256) m = fmaxf(m, s[j]);
    red[t] = m;
    for (int h = 128; h > 0; h >>= 1) {
        __syncthreads();
        if (t < h) red[t] = fmaxf(red[t], red[t + h]);
    }
    __syncthreads();
    m = red[0];
    double* acc = head + (size_t)blockIdx.x * (D + 1);
    for (int j = t; j < n; j += 256) {
        const float v = s[j] - m;
        if (v > kRefine) {
            const double* pj = p + (size_t)j * D;
            double dot = -(double)m;
            for (int d = 0; d < D; ++d) dot = fma(qi[d], pj[d], dot);
            const double w = exp(dot);
            for (int d = 0; d < D; ++d) atomicAdd(&acc[d], w * pj[d]);
            atomicAdd(&acc[D], w);
            s[j] = 0.0f;
        } else {
            s[j] = expf(v);
        }
    }
}

// parts holds `count` partial results of (D+1) x stride each.
extern "C" __global__ void k_energy32(const float* parts, const double* head, const double* q, const float* peak,
                                      double* energy, int* flag, int D, int m, int stride, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    const float* u = parts + (size_t)i * (D + 1);
    const size_t step = (size_t)stride * (D + 1);
    const double* top = head + (size_t)i * (D + 1);
    double tail = 0.0;
    for (int b = 0; b < count; ++b) tail += u[b * step + D];
    const double inv = 1.0 / (top[D] + tail);
    tail *= inv;
    double e = 0.0, qq = 0.0;
    for (int d = 0; d < D; ++d) {
        double v = top[d];
        for (int b = 0; b < count; ++b) v += u[b * step + d];
        v *= inv;
        e += v * v;
        qq += q[(size_t)i * D + d] * q[(size_t)i * D + d];
    }
    energy[i] = e;
    // Error model: dU = eps |p|max * tail share * (kSumErr + kScoreErr |q||p|max), dE = 2 |U| dU.
    const double eps = 5.96e-8, pmax = sqrt((double)*peak), score = eps * sqrt(qq) * pmax;
    const double du = pmax * tail * (kSumErr * eps + kScoreErr * score);
    const double de = 2.0 * sqrt(e) * du;
    if (!(de <= 0.5 * (1e-6 + 1e-5 * e)) || !(score < 0.01)) *flag = 1;
}

#endif  // __CUDACC__

#ifndef __CUDACC_RTC__

#ifndef LAUNCH
#include <cublas_v2.h>
#include <cuda_runtime.h>
#define LAUNCH(kernel, grid, block, shmem, stream, ...) kernel<<<grid, block, shmem, stream>>>(__VA_ARGS__)
#define ALLOW_SHARED(kernel, bytes) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string g_error;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check_blas(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string((int)s));
}

// Grow-only device buffer. Only the allocation outlives a call, never its contents.
struct DeviceBuffer {
    void* ptr = nullptr;
    size_t cap = 0;
    template <class T>
    T* get(size_t count) {
        const size_t bytes = std::max<size_t>(count * sizeof(T), 1);
        if (bytes > cap) {
            if (ptr) check(cudaFree(ptr), "cudaFree");
            ptr = nullptr;
            cap = 0;
            check(cudaMalloc(&ptr, bytes), "cudaMalloc");
            cap = bytes;
        }
        return static_cast<T*>(ptr);
    }
};

// Grow-only page-locked host buffer used to stage transfers.
struct HostBuffer {
    void* ptr = nullptr;
    size_t cap = 0;
    template <class T>
    T* get(size_t bytes, unsigned flags = cudaHostAllocDefault) {
        if (bytes > cap) {
            if (ptr) check(cudaFreeHost(ptr), "cudaFreeHost");
            ptr = nullptr;
            cap = 0;
            check(cudaHostAlloc(&ptr, bytes, flags), "cudaHostAlloc");
            cap = bytes;
        }
        return static_cast<T*>(ptr);
    }
};

cublasHandle_t g_blas = nullptr;
// All kernels run on g_main. g_up and g_down overlap transfers with them.
cudaStream_t g_main, g_up, g_down;
constexpr int kMaxBands = 32;
constexpr size_t kBandCells = 128 * 1024;
cudaEvent_t g_small_ready, g_grid_ready, g_energy_ready, g_band_ready[kMaxBands];
HostBuffer h_small, h_grid_up, h_grid_down, h_energy;
DeviceBuffer b_P1, b_M, b_Q, b_S, b_U, b_energy, b_coords, b_grid, b_next, b_grid32, b_next32, b_owner, b_sum, b_P, b_P1f, b_Qf, b_Sf, b_parts, b_head, b_stat;
int g_fallbacks = 0;

// Odd polynomial fits of g(u) = -0.1 tanh(u) + 0.05 sin(u) on [-R, R], max error about 3e-9.
struct PolyFit { double limit; int terms; double c[10]; };
const PolyFit kFits[6] = {
    {0.42, 4, {-0.049999937193295631, 0.024995201407371225, -0.012816959217256802, 0.0046056484989723985}},
    {0.62, 5, {-0.049999948230661069, 0.024997258115896821, -0.012875631878034154, 0.0051316101168622855, -0.0014598986010821218}},
    {0.82, 6, {-0.049999955209348398, 0.024998088089961856, -0.012893105366070672, 0.0052601558104633092, -0.0018429339009600767, 0.0003969847868530807}},
    {1.02, 7, {-0.049999958690524343, 0.024998470428749281, -0.012900096434701627, 0.0053062830515294302, -0.0019787592709160687, 0.00057951546038671113, -9.1318605635121205e-05}},
    {1.22, 8, {-0.049999959950124864, 0.024998658997787596, -0.012903412566421444, 0.0053269915788809307, -0.002038770876987847, 0.00066736644077233971, -0.00015438702198699011, 1.7645447562377941e-05}},
    {1.6, 10, {-0.049999965141354838, 0.024998952912650932, -0.012907284792626459, 0.0053476534545103928, -0.002094068811605235, 0.00074891008085375553, -0.00022241211367616374, 4.8601957036177701e-05, -6.6743239875154141e-06, 4.2256704775013379e-07}},
};

constexpr int kRowsPerChunk = 1024;
// A negative field cancelling against positive values loses FP32 relative accuracy; beyond this use FP64.
constexpr float kMaxNegative = 4.0f;

void init() {
    if (g_blas) return;
    cudaSetDeviceFlags(cudaDeviceScheduleSpin);  // lowest wake-up latency; harmless if the context already exists
    for (cudaStream_t* st : {&g_main, &g_up, &g_down}) check(cudaStreamCreate(st), "cudaStreamCreate");
    for (cudaEvent_t* e : {&g_small_ready, &g_grid_ready, &g_energy_ready}) check(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "cudaEventCreate");
    for (cudaEvent_t& e : g_band_ready) check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
    check_blas(cublasCreate(&g_blas), "cublasCreate");
    check_blas(cublasSetStream(g_blas, g_main), "cublasSetStream");
    // More than 48 KB of shared memory is an explicit opt-in per kernel.
    check(ALLOW_SHARED(k_tiles, kStencilShared), "shared memory opt-in");
}

// Stages 2 and 3 in FP64, for inputs the FP32 path declines.
void field64(const double* grid, const long long* dC, const double* dE, int N, int H, int W, int steps, double dt, double* out) {
    const size_t cells = (size_t)H * W;
    double* u = b_grid.get<double>(cells);
    check(cudaMemcpy(u, grid, cells * sizeof(double), cudaMemcpyHostToDevice), "copy grid");
    LAUNCH(k_scatter, dim3((N + 127) / 128), dim3(128), 0, g_main, u, dC, dE, N, W);
    double* v = b_next.get<double>(cells);
    for (int s = 0; s < steps; ++s) {
        LAUNCH(k_step, dim3((W + 63) / 64, (H + 3) / 4), dim3(64, 4), 0, g_main, (const double*)u, v, H, W, dt);
        std::swap(u, v);
    }
    check(cudaGetLastError(), "FP64 field");
    check(cudaStreamSynchronize(g_main), "FP64 field");
    check(cudaMemcpy(out, u, cells * sizeof(double), cudaMemcpyDeviceToHost), "copy result");
}

StencilCoef make_coef(double dt) {
    StencilCoef k = {};
    k.a = (float)(0.2 * dt);
    k.centre = (float)(-0.8 * dt);
    k.r_tanh = (float)(-0.1 * dt);
    k.r_sin = (float)(0.05 * dt);
    for (int f = 0; f < kFitCount; ++f) {
        k.limit[f] = (float)kFits[f].limit;
        for (int i = 0; i < kFits[f].terms; ++i) k.q[f][i] = (float)(dt * (kFits[f].c[i] - (i == 0 ? 0.8 : 0.0)));
    }
    k.force_exact = !(dt >= 0.0 && dt <= 1.0);
    return k;
}

// Runs all steps and returns whichever of u and v holds the result.
float* run_stencil(float* u, float* v, int H, int W, int steps, double dt) {
    if (steps <= 0) return u;
    const StencilCoef coef = make_coef(dt);
    // Even split of the grid into tiles, so no block is much smaller than the rest.
    const int nx = (W + kTileW - 2 * kTimeBlock - 1) / (kTileW - 2 * kTimeBlock);
    const int ny = (H + kTileH - 2 * kTimeBlock - 1) / (kTileH - 2 * kTimeBlock);
    const int cw = (W + nx - 1) / nx, ch = (H + ny - 1) / ny;
    const dim3 tiles((W + cw - 1) / cw, (H + ch - 1) / ch);
    const int passes = (steps + kTimeBlock - 1) / kTimeBlock;
    for (int p = 0, done = 0; p < passes; ++p) {
        const int k = (steps - done + passes - p - 1) / (passes - p);
        LAUNCH(k_tiles, tiles, dim3(kTileW * kSegments), kStencilShared, g_main, (const float*)u, v, H, W, ch, cw, k, coef);
        std::swap(u, v);
        done += k;
    }
    return u;
}

int band_count(size_t cells) { return (int)std::min<size_t>(kMaxBands, (cells + kBandCells - 1) / kBandCells); }

// Convert the grid to FP32 band by band, queueing each band's upload as soon as it is ready.
// Returns the most negative value.
float upload_grid(const double* grid, float* host, float* u, size_t cells) {
    const int bands = band_count(cells);
    float low = 0.0f;
    for (int b = 0; b < bands; ++b) {
        const long long lo = cells * b / bands, hi = cells * (b + 1) / bands;
#pragma omp parallel for simd reduction(min : low) schedule(static)
        for (long long i = lo; i < hi; ++i) {
            const float v = (float)grid[i];  // host is write-combined: never read it back
            host[i] = v;
            low = std::min(low, v);
        }
        check(cudaMemcpyAsync(u + lo, host + lo, (hi - lo) * sizeof(float), cudaMemcpyHostToDevice, g_up), "upload grid");
    }
    return low;
}

// Queue stages 2 and 3 in FP32, followed by the downloads. Nothing here blocks.
void field32(const long long* dC, const double* dE, const int* owner, int N, int H, int W, int steps, double dt, float* host) {
    const size_t cells = (size_t)H * W;
    float* u = b_grid32.get<float>(cells);
    float* v = b_next32.get<float>(cells);
    double* sum = b_sum.get<double>(N);
    const dim3 blocks((N + 127) / 128), block(128);
    check(cudaMemsetAsync(sum, 0, N * sizeof(double), g_main), "clear sum");
    LAUNCH(k_gather, blocks, block, 0, g_main, sum, owner, dC, dE, N, W);
    LAUNCH(k_deposit, blocks, block, 0, g_main, u, (const double*)sum, owner, dC, N, W);
    u = run_stencil(u, v, H, W, steps, dt);
    const int bands = band_count(cells);
    for (int b = 0; b < bands; ++b) {
        const size_t lo = cells * b / bands, hi = cells * (b + 1) / bands;
        check(cudaMemcpyAsync(host + lo, u + lo, (hi - lo) * sizeof(float), cudaMemcpyDeviceToHost, g_main), "download grid");
        check(cudaEventRecord(g_band_ready[b], g_main), "cudaEventRecord");
    }
}

// Widen each band as it lands. The pages of a fresh NumPy array are touched while the GPU is still
// busy, so their page faults cost no extra time.
void collect_grid(const float* host, double* out, size_t cells) {
    const int bands = band_count(cells);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)cells; i += 512) out[i] = 0.0;
    for (int b = 0; b < bands; ++b) {
        const long long lo = cells * b / bands, hi = cells * (b + 1) / bands;
        check(cudaEventSynchronize(g_band_ready[b]), "wait for grid");
#pragma omp parallel for simd schedule(static)
        for (long long i = lo; i < hi; ++i) out[i] = host[i];
    }
}

// Stage 1 in FP64: Q = P M / sqrt(D), then S = Q P^T, softmax and U = A P for a chunk of rows at a time.
void attention64(const double* P, const double* dM, double* dE, int N, int D) {
    const int D1 = D + 1;
    std::vector<double> padded((size_t)N * D1);
    for (int i = 0; i < N; ++i) {
        std::copy(P + (size_t)i * D, P + (size_t)(i + 1) * D, padded.data() + (size_t)i * D1);
        padded[(size_t)i * D1 + D] = 1.0;
    }
    double* dP1 = b_P1.get<double>(padded.size());
    double* dQ = b_Q.get<double>((size_t)N * D);
    check(cudaMemcpy(dP1, padded.data(), padded.size() * sizeof(double), cudaMemcpyHostToDevice), "copy P");
    const double alpha = 1.0 / std::sqrt((double)D), one = 1.0, zero = 0.0;
    check_blas(cublasDgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, D, N, D, &alpha, dM, D, dP1, D1, &zero, dQ, D), "Q = PM");
    const int chunk = std::min(kRowsPerChunk, N);
    double* dS = b_S.get<double>((size_t)N * chunk);
    double* dU = b_U.get<double>((size_t)D1 * chunk);
    for (int i0 = 0; i0 < N; i0 += chunk) {
        const int m = std::min(chunk, N - i0);
        check_blas(cublasDgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, N, m, D, &one, dP1, D1, dQ + (size_t)i0 * D, D, &zero, dS, N), "S = QP^T");
        LAUNCH(k_exp_rows, dim3(m), dim3(256), 0, g_main, dS, N);
        check_blas(cublasDgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, D1, m, N, &one, dP1, D1, dS, N, &zero, dU, D1), "U = AP");
        LAUNCH(k_energy, dim3((m + 127) / 128), dim3(128), 0, g_main, (const double*)dU, dE + i0, D, m);
    }
}

// Stage 1 in mixed precision. stat[0] = max |p|^2 (float bits), stat[1] = error flag, both zeroed by the caller.
void attention32(const double* dP, const double* dM, double* dE, int* stat, int N, int D) {
    const int D1 = D + 1;
    const cudaStream_t s0 = g_main;
    double* dQ = b_Q.get<double>((size_t)N * D);
    float* p1 = b_P1f.get<float>((size_t)N * D1);
    float* q = b_Qf.get<float>((size_t)N * D);
    const int chunk = std::min(kRowChunk32, N), blocks = (N + kColBlock - 1) / kColBlock;
    float* S = b_Sf.get<float>((size_t)N * chunk);
    float* parts = b_parts.get<float>((size_t)D1 * chunk * blocks);
    double* head = b_head.get<double>((size_t)D1 * chunk);

    const double alpha = 1.0 / std::sqrt((double)D), zero64 = 0.0;
    const float one = 1.0f, zero = 0.0f;
    LAUNCH(k_pad, dim3((N + 127) / 128), dim3(128), 0, s0, dP, p1, (float*)stat, D, N);
    check_blas(cublasDgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, D, N, D, &alpha, dM, D, dP, D, &zero64, dQ, D), "Q = PM");
    LAUNCH(k_narrow, dim3((N * D + 255) / 256), dim3(256), 0, s0, (const double*)dQ, q, N * D);
    for (int i0 = 0; i0 < N; i0 += chunk) {
        const int m = std::min(chunk, N - i0);
        const double* q64 = dQ + (size_t)i0 * D;
        check_blas(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, N, m, D, &one, p1, D1, q + (size_t)i0 * D, D, &zero, S, N), "S = QP^T");
        check(cudaMemsetAsync(head, 0, (size_t)D1 * m * sizeof(double), s0), "clear head");
        LAUNCH(k_exp_rows32, dim3(m), dim3(256), 0, s0, S, head, q64, dP, D, N);
        for (int b = 0; b < blocks; ++b) {
            const int j0 = b * kColBlock, nj = std::min(kColBlock, N - j0);
            check_blas(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, D1, m, nj, &one, p1 + (size_t)j0 * D1, D1, S + j0, N, &zero,
                                   parts + (size_t)b * D1 * chunk, D1), "U = AP");
        }
        LAUNCH(k_energy32, dim3((m + 127) / 128), dim3(128), 0, s0, (const float*)parts, (const double*)head, q64, (const float*)stat,
               dE + i0, stat + 1, D, m, chunk, blocks);
    }
}

void parallel_copy(void* dst, const void* src, size_t bytes) {
    const long long blocks = (bytes + 65535) / 65536;
#pragma omp parallel for schedule(static) if (blocks > 4)
    for (long long b = 0; b < blocks; ++b) {
        const size_t lo = (size_t)b * 65536;
        std::memcpy((char*)dst + lo, (const char*)src + lo, std::min<size_t>(65536, bytes - lo));
    }
}

void solve(const double* P, const double* M, const double* grid, const long long* coords, int N, int D, int H, int W,
           int steps, double dt, double* out_grid, double* out_energy) {
    init();
    const size_t cells = (size_t)H * W, bytesP = (size_t)N * D * sizeof(double), bytesM = (size_t)D * D * sizeof(double);
    const size_t bytesC = (size_t)N * 2 * sizeof(long long), bytesE = (size_t)N * sizeof(double);
    // cuBLAS is column-major, so the row-major (N, D) array P is a D x N matrix, one column per particle.
    double* dP = b_P.get<double>((size_t)N * D);
    double* dM = b_M.get<double>((size_t)D * D);
    double* dE = b_energy.get<double>(N);
    long long* dC = b_coords.get<long long>((size_t)N * 2);
    int* stat = b_stat.get<int>(2);
    int* owner = b_owner.get<int>(cells);
    float* u = b_grid32.get<float>(cells);
    char* small = h_small.get<char>(bytesP + bytesM + bytesC, cudaHostAllocWriteCombined);
    float* grid_up = h_grid_up.get<float>(cells * sizeof(float), cudaHostAllocWriteCombined);
    float* grid_down = h_grid_down.get<float>(cells * sizeof(float));
    char* energy_down = h_energy.get<char>(bytesE + 2 * sizeof(int));

    // Attention needs only P and M: send them first and start it.
    parallel_copy(small, P, bytesP);
    std::memcpy(small + bytesP, M, bytesM);
    check(cudaMemcpyAsync(dP, small, bytesP, cudaMemcpyHostToDevice, g_up), "copy P");
    check(cudaMemcpyAsync(dM, small + bytesP, bytesM, cudaMemcpyHostToDevice, g_up), "copy M");
    check(cudaEventRecord(g_small_ready, g_up), "cudaEventRecord");
    check(cudaStreamWaitEvent(g_main, g_small_ready, 0), "cudaStreamWaitEvent");
    check(cudaMemsetAsync(stat, 0, 2 * sizeof(int), g_main), "clear flags");
    attention32(dP, dM, dE, stat, N, D);
    check(cudaEventRecord(g_energy_ready, g_main), "cudaEventRecord");

    // Meanwhile: coordinates, cell owners and the grid.
    std::memcpy(small + bytesP + bytesM, coords, bytesC);
    check(cudaMemcpyAsync(dC, small + bytesP + bytesM, bytesC, cudaMemcpyHostToDevice, g_up), "copy coords");
    check(cudaMemsetAsync(owner, 0x7f, cells * sizeof(int), g_up), "clear owner");
    LAUNCH(k_owner, dim3((N + 127) / 128), dim3(128), 0, g_up, owner, (const long long*)dC, N, W);
    const bool field_ok = upload_grid(grid, grid_up, u, cells) >= -kMaxNegative;
    check(cudaEventRecord(g_grid_ready, g_up), "cudaEventRecord");
    check(cudaStreamWaitEvent(g_main, g_grid_ready, 0), "cudaStreamWaitEvent");

    // Energy and the error flag travel back while the stencil runs.
    check(cudaStreamWaitEvent(g_down, g_energy_ready, 0), "cudaStreamWaitEvent");
    check(cudaMemcpyAsync(energy_down, dE, bytesE, cudaMemcpyDeviceToHost, g_down), "copy energy");
    check(cudaMemcpyAsync(energy_down + bytesE, stat, 2 * sizeof(int), cudaMemcpyDeviceToHost, g_down), "copy flags");

    // The field is computed before the flag is known; a raised flag discards it.
    if (field_ok) field32(dC, dE, owner, N, H, W, steps, dt, grid_down);
    check(cudaGetLastError(), "kernel launch");
    check(cudaStreamSynchronize(g_down), "attention");
    const bool attention_ok = reinterpret_cast<const int*>(energy_down + bytesE)[1] == 0;
    if (!attention_ok) {
        g_fallbacks += 1;
        check(cudaStreamSynchronize(g_main), "discarded field");
        attention64(P, dM, dE, N, D);
        check(cudaMemcpyAsync(energy_down, dE, bytesE, cudaMemcpyDeviceToHost, g_main), "copy energy");
        if (field_ok) {
            check(cudaMemcpyAsync(u, grid_up, cells * sizeof(float), cudaMemcpyHostToDevice, g_main), "upload grid");
            field32(dC, dE, owner, N, H, W, steps, dt, grid_down);
        }
        check(cudaStreamSynchronize(g_main), "FP64 attention");
    }
    std::memcpy(out_energy, energy_down, bytesE);
    if (field_ok) {
        collect_grid(grid_down, out_grid, cells);
    } else {
        g_fallbacks += 1000;
        field64(grid, dC, dE, N, H, W, steps, dt, out_grid);
    }
    check(cudaGetLastError(), "kernel launch");
}

}  // namespace

extern "C" {

const char* lf_error() { return g_error.c_str(); }
int lf_fallbacks() { return g_fallbacks; }  // for testing: attention re-runs + 1000 * field re-runs

// Creates the context and loads every kernel at import time by solving a small dummy problem.
int lf_init() {
    try {
        const int N = 256, D = 8, H = 160, W = 160;
        std::vector<double> P(N * D, 0.1), M(D * D, 0.1), grid(H * W, 0.5), out(H * W), energy(N);
        std::vector<long long> coords(2 * N, 1);
        solve(P.data(), M.data(), grid.data(), coords.data(), N, D, H, W, 9, 0.05, out.data(), energy.data());
        return 0;
    } catch (const std::exception& e) {
        g_error = e.what();
        return 1;
    }
}

int lf_solve(const double* P, const double* M, const double* grid, const long long* coords, int N, int D, int H, int W,
             int steps, double dt, double* out_grid, double* out_energy) {
    try {
        solve(P, M, grid, coords, N, D, H, W, steps, dt, out_grid, out_energy);
        return 0;
    } catch (const std::exception& e) {
        g_error = e.what();
        return 1;
    }
}

}  // extern "C"

#endif  // !__CUDACC_RTC__
