// LegacyFlow on one V100.
//   stream attn: P, M, coords -> attention energy --\
//   stream main: grid upload --------------------------> scatter -> stencil -> download
//
// Simulation state and attention are FP64. The grid transfers and the bounded reaction term
// use FP32, whose rounding is far below the 1e-5/1e-6 tolerance, unless the input grid holds
// large values (see kGridLimit). Attention stays FP64: an energy of ~100 leaks into
// neighbouring cells, where it can cancel to near zero and expose an FP32-sized error.
//
// Build switches, for measuring each optimisation separately:
//   XFER64  send the grid as FP64
//   TILE_K  stencil steps per pass (0: one step per pass, no tiling)
//   TILE_X, TILE_Y  tile size including the halo
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#include "host.h"

#ifndef TILE_K
#define TILE_K 3
#endif
#ifndef TILE_X
#define TILE_X 64
#endif
#ifndef TILE_Y
#define TILE_Y 32
#endif

namespace {

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void check(cublasStatus_t e, const char* what) {
  if (e != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + ": " + cublasGetStatusString(e));
}
#define CK(x) check((x), #x)

// ---------------------------------------------------------------- kernels

constexpr int kRowThreads = 256;

template <class Op>
__device__ double block_reduce(double* s, double v, Op op) {
  const int t = threadIdx.x;
  s[t] = v;
  for (int h = kRowThreads / 2; h > 0; h >>= 1) {
    __syncthreads();
    if (t < h) s[t] = op(s[t], s[t + h]);
  }
  __syncthreads();
  return s[0];
}

// One block per row: S -> exp(S - rowmax) in place, with the row sum in denom.
__global__ void softmax_rows(double* S, int n, double* denom) {
  __shared__ double s[kRowThreads];
  double* row = S + (size_t)blockIdx.x * n;
  double m = -DBL_MAX;
  for (int j = threadIdx.x; j < n; j += kRowThreads) m = fmax(m, row[j]);
  m = block_reduce(s, m, [](double a, double b) { return fmax(a, b); });
  __syncthreads();  // everyone has read s[0] before it is reused
  double sum = 0.0;
  for (int j = threadIdx.x; j < n; j += kRowThreads) {
    const double e = exp(row[j] - m);
    row[j] = e;
    sum += e;
  }
  sum = block_reduce(s, sum, [](double a, double b) { return a + b; });
  if (threadIdx.x == 0) denom[blockIdx.x] = sum;
}

// energy[i] = |U_i / denom_i|^2, where U is not yet normalised.
__global__ void row_energy(const double* U, const double* denom, int rows, int d, double* energy) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows) return;
  const double inv = 1.0 / denom[i];
  double e = 0.0;
  for (int k = 0; k < d; ++k) {
    const double u = U[(size_t)i * d + k] * inv;
    e += u * u;
  }
  energy[i] = e;
}

template <class From, class To>
__global__ void convert(const From* a, To* b, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = (To)a[i];
}

// Atomic, so particles sharing a cell all count.
__global__ void scatter_add(double* grid, int w, const int64_t* coords, const double* energy, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(&grid[(size_t)coords[2 * i] * w + coords[2 * i + 1]], energy[i]);
}

template <bool Fast>
__device__ __forceinline__ double update(double x, double up, double down, double left, double right,
                                         double dt) {
  double f;
  if (Fast) {
    const float y = (float)x;
    f = (double)(-0.1f * tanhf(y) + 0.05f * sinf(y));
  } else {
    f = -0.1 * tanh(x) + 0.05 * sin(x);
  }
  return x + dt * (0.2 * (up + down + left + right - 4.0 * x) + f);
}

template <bool Fast>
__global__ void stencil(const double* __restrict__ a, double* __restrict__ b, int h, int w, double dt) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r >= h || c >= w) return;
  const size_t row = (size_t)r * w;
  b[row + c] = update<Fast>(a[row + c], a[(size_t)(r == 0 ? h - 1 : r - 1) * w + c],
                            a[(size_t)(r == h - 1 ? 0 : r + 1) * w + c],
                            a[row + (c == 0 ? w - 1 : c - 1)], a[row + (c == w - 1 ? 0 : c + 1)], dt);
}

#if TILE_K > 0
constexpr int kTileThreads = TILE_X * TILE_Y / 4 > 1024 ? 1024 : TILE_X * TILE_Y / 4;
constexpr int kCoreX = TILE_X - 2 * TILE_K, kCoreY = TILE_Y - 2 * TILE_K;

// Advances up to TILE_K steps. Each block loads its core plus a TILE_K-wide halo into
// shared memory; the valid region shrinks by one cell per side per step.
// Needs h >= TILE_Y and w >= TILE_X, so that a coordinate wraps at most once.
template <bool Fast>
__global__ void stencil_tile(const double* __restrict__ a, double* __restrict__ b, int h, int w,
                             double dt, int steps) {
  extern __shared__ double shared[];  // two tiles; dynamic because static memory stops at 48 KB
  double* const s[2] = {shared, shared + TILE_Y * TILE_X};
  const int r0 = (int)blockIdx.y * kCoreY - TILE_K, c0 = (int)blockIdx.x * kCoreX - TILE_K;
  const int tid = threadIdx.x;
  for (int i = tid; i < TILE_Y * TILE_X; i += kTileThreads) {
    int r = r0 + i / TILE_X, c = c0 + i % TILE_X;
    r += r < 0 ? h : (r >= h ? -h : 0);
    c += c < 0 ? w : (c >= w ? -w : 0);
    s[0][i] = a[(size_t)r * w + c];
  }
  __syncthreads();
  for (int t = 1; t <= steps; ++t) {
    const double* p = s[(t - 1) & 1];
    double* q = s[t & 1];
    for (int i = tid; i < TILE_Y * TILE_X; i += kTileThreads) {
      const int y = i / TILE_X, x = i % TILE_X;
      if (y >= t && y < TILE_Y - t && x >= t && x < TILE_X - t)
        q[i] = update<Fast>(p[i], p[i - TILE_X], p[i + TILE_X], p[i - 1], p[i + 1], dt);
    }
    __syncthreads();
  }
  const double* p = s[steps & 1];
  for (int i = tid; i < TILE_Y * TILE_X; i += kTileThreads) {
    const int y = i / TILE_X, x = i % TILE_X, r = r0 + y, c = c0 + x;
    if (y >= TILE_K && y < TILE_Y - TILE_K && x >= TILE_K && x < TILE_X - TILE_K && r < h && c < w)
      b[(size_t)r * w + c] = p[i];
  }
}
#endif

// Runs all steps and returns whichever buffer holds the result.
template <bool Fast>
double* diffuse(double* cur, double* nxt, int h, int w, int steps, double dt, cudaStream_t stream) {
#if TILE_K > 0
  if (h >= TILE_Y && w >= TILE_X) {
    constexpr size_t shared = 2 * sizeof(double) * TILE_Y * TILE_X;
    CK(cudaFuncSetAttribute(stencil_tile<Fast>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    const dim3 tiles((w + kCoreX - 1) / kCoreX, (h + kCoreY - 1) / kCoreY);
    while (steps > 0) {
      const int k = std::min(steps, TILE_K);
      stencil_tile<Fast><<<tiles, kTileThreads, shared, stream>>>(cur, nxt, h, w, dt, k);
      std::swap(cur, nxt);
      steps -= k;
    }
  }
#endif
  const dim3 block(64, 4), blocks((w + 63) / 64, (h + 3) / 4);
  for (; steps > 0; --steps) {
    stencil<Fast><<<blocks, block, 0, stream>>>(cur, nxt, h, w, dt);
    std::swap(cur, nxt);
  }
  return cur;
}

// ---------------------------------------------------------------- resources

// Device scratch that only grows. Holds no results between calls.
struct DeviceBuffer {
  void* p = nullptr;
  size_t cap = 0;
  template <class T>
  T* get(size_t count) {
    const size_t bytes = std::max<size_t>(count * sizeof(T), 1);
    if (bytes > cap) {
      if (p) CK(cudaFree(p));
      p = nullptr;
      cap = 0;
      CK(cudaMalloc(&p, bytes));
      cap = bytes;
    }
    return static_cast<T*>(p);
  }
};

constexpr int kSlots = 8;
constexpr size_t kSlotBytes = size_t(2) << 20;

// |grid| up to this is sent as FP32 (error <= 2.4e-7) and uses the FP32 reaction. Larger
// values of mixed sign can cancel to near zero, where an FP32 error would show.
constexpr double kGridLimit = 8.0;

struct Context {
  cudaStream_t attn, main;
  cudaEvent_t energy_ready;
  cublasHandle_t blas;
  char* slot[kSlots];
  cudaEvent_t slot_free[kSlots];
  int next = 0;
  DeviceBuffer P, M, Q, coords, S, U, denom, energy, g0, g1, gf;

  Context() {
    CK(cudaStreamCreateWithFlags(&attn, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&main, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&energy_ready, cudaEventDisableTiming));
    CK(cublasCreate(&blas));
    CK(cublasSetStream(blas, attn));
    for (int i = 0; i < kSlots; ++i) {
      CK(cudaHostAlloc((void**)&slot[i], kSlotBytes, cudaHostAllocDefault));
      CK(cudaEventCreateWithFlags(&slot_free[i], cudaEventDisableTiming));
    }
  }

  int take_slot() {
    const int k = next;
    next = (next + 1) % kSlots;
    CK(cudaEventSynchronize(slot_free[k]));
    return k;
  }

  // Pageable -> pinned ring -> device; each CPU copy overlaps the previous slots' DMA.
  void upload(void* dst, const void* src, size_t bytes, cudaStream_t stream) {
    static_assert(sizeof(double) == 8, "all inputs are 8-byte elements");
    for (size_t off = 0; off < bytes; off += kSlotBytes) {
      const size_t len = std::min(kSlotBytes, bytes - off);
      const int k = take_slot();
      host_copy((double*)slot[k], (const double*)((const char*)src + off), len / 8);
      CK(cudaMemcpyAsync((char*)dst + off, slot[k], len, cudaMemcpyHostToDevice, stream));
      CK(cudaEventRecord(slot_free[k], stream));
    }
  }

  // As upload, but sent as FP32. Stops and returns false if some |src| exceeds the limit.
  bool upload_narrow(float* dst, const double* src, size_t n, double limit, cudaStream_t stream) {
    constexpr size_t step = kSlotBytes / sizeof(float);
    for (size_t off = 0; off < n; off += step) {
      const size_t len = std::min(step, n - off);
      const int k = take_slot();
      if (!(host_narrow((float*)slot[k], src + off, len) <= limit)) return false;
      CK(cudaMemcpyAsync(dst + off, slot[k], len * sizeof(float), cudaMemcpyHostToDevice, stream));
      CK(cudaEventRecord(slot_free[k], stream));
    }
    return true;
  }

  // Device FP32 -> pinned ring -> caller's FP64 array; widening overlaps later DMA.
  void download_widen(double* dst, const float* src, size_t n, cudaStream_t stream) {
    constexpr size_t step = kSlotBytes / sizeof(float);
    const size_t chunks = (n + step - 1) / step;
    int used[kSlots];
    size_t sent = 0;
    for (size_t done = 0; done < chunks; ++done) {
      for (; sent < chunks && sent < done + kSlots; ++sent) {
        const int k = used[sent % kSlots] = take_slot();
        const size_t off = sent * step;
        CK(cudaMemcpyAsync(slot[k], src + off, std::min(step, n - off) * sizeof(float),
                           cudaMemcpyDeviceToHost, stream));
        CK(cudaEventRecord(slot_free[k], stream));
      }
      const int k = used[done % kSlots];
      CK(cudaEventSynchronize(slot_free[k]));
      const size_t off = done * step;
      host_widen(dst + off, (const float*)slot[k], std::min(step, n - off));
    }
  }
};

Context& context() {
  static Context* c = new Context;  // left to the driver at process exit
  return *c;
}

std::mutex g_mutex;
thread_local std::string g_error;

template <class F>
int guarded(F f) {
  try {
    f();
    return 0;
  } catch (const std::exception& e) {
    g_error = e.what();
    return 1;
  }
}

template <class From, class To>
void convert_on(const From* a, To* b, size_t n, cudaStream_t stream) {
  convert<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(a, b, n);
}

// Queues energy[i] = |softmax(S_i) P|^2 on the attention stream.
void attention(Context& c, const double* P, const double* M, int n, int d, double* energy) {
  const size_t nd = (size_t)n * d;
  double* dP = c.P.get<double>(nd);
  double* dM = c.M.get<double>((size_t)d * d);
  double* dQ = c.Q.get<double>(nd);

  // Rows per chunk: the score matrix takes at most about 1 GiB whatever N is.
  const int chunk = (int)std::min<size_t>(n, std::max<size_t>(1, (size_t(1) << 27) / n));
  double* S = c.S.get<double>((size_t)chunk * n);
  double* U = c.U.get<double>((size_t)chunk * d);
  double* denom = c.denom.get<double>(chunk);

  c.upload(dM, M, sizeof(double) * d * d, c.attn);
  c.upload(dP, P, sizeof(double) * nd, c.attn);

  // Row-major (N, D) is column-major (D, N), so rows here are cuBLAS columns.
  const double scale = 1.0 / std::sqrt((double)d), one = 1.0, zero = 0.0;
  const auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
  CK(cublasDgemm(c.blas, N, N, d, n, d, &scale, dM, d, dP, d, &zero, dQ, d));  // Q = P M / sqrt(D)
  for (int i = 0; i < n; i += chunk) {
    const int rows = std::min(chunk, n - i);
    CK(cublasDgemm(c.blas, T, N, n, rows, d, &one, dP, d, dQ + (size_t)i * d, d, &zero, S, n));
    softmax_rows<<<rows, kRowThreads, 0, c.attn>>>(S, n, denom);
    CK(cublasDgemm(c.blas, N, N, d, rows, n, &one, dP, d, S, n, &zero, U, d));
    row_energy<<<(rows + 127) / 128, 128, 0, c.attn>>>(U, denom, rows, d, energy + i);
  }
}

void solve(const double* P, const double* M, const double* grid, const int64_t* coords, int n, int d,
           int h, int w, int steps, double dt, double* out_grid, double* out_energy) {
  Context& c = context();
  const size_t cells = (size_t)h * w;
  int64_t* dC = c.coords.get<int64_t>((size_t)n * 2);
  double* dE = c.energy.get<double>(n);
  double* cur = c.g0.get<double>(cells);
  double* nxt = c.g1.get<double>(cells);
  float* gf = c.gf.get<float>(cells);

  // Attention is queued first so that it runs while the grid is uploading.
  attention(c, P, M, n, d, dE);
  c.upload(dC, coords, sizeof(int64_t) * n * 2, c.attn);
  CK(cudaGetLastError());
  CK(cudaEventRecord(c.energy_ready, c.attn));
  CK(cudaMemcpyAsync(out_energy, dE, sizeof(double) * n, cudaMemcpyDeviceToHost, c.attn));

#ifdef XFER64
  const bool fast = true, narrow = false;
#else
  const bool fast = c.upload_narrow(gf, grid, cells, kGridLimit, c.main), narrow = fast;
#endif
  if (narrow)
    convert_on(gf, cur, cells, c.main);
  else
    c.upload(cur, grid, sizeof(double) * cells, c.main);

  CK(cudaStreamWaitEvent(c.main, c.energy_ready, 0));
  scatter_add<<<(n + 127) / 128, 128, 0, c.main>>>(cur, w, dC, dE, n);
  cur = fast ? diffuse<true>(cur, nxt, h, w, steps, dt, c.main)
             : diffuse<false>(cur, nxt, h, w, steps, dt, c.main);

  if (narrow) {  // each cell's own rounding is 6e-8 relative, whatever its size
    convert_on(cur, gf, cells, c.main);
    CK(cudaGetLastError());
    c.download_widen(out_grid, gf, cells, c.main);
  } else {
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(out_grid, cur, sizeof(double) * cells, cudaMemcpyDeviceToHost, c.main));
  }
  CK(cudaStreamSynchronize(c.attn));
  CK(cudaStreamSynchronize(c.main));
}

}  // namespace

extern "C" {

const char* lf_error() { return g_error.c_str(); }

int lf_init() {
  return guarded([] {
    std::lock_guard<std::mutex> lock(g_mutex);
    context();
  });
}

void* lf_host_alloc(size_t bytes) {
  void* p = nullptr;
  return guarded([&] { CK(cudaHostAlloc(&p, bytes, cudaHostAllocDefault)); }) ? nullptr : p;
}

int lf_host_free(void* p) {
  return guarded([&] { CK(cudaFreeHost(p)); });
}

int lf_solve(const double* P, const double* M, const double* grid, const int64_t* coords, int n, int d,
             int h, int w, int steps, double dt, double* out_grid, double* out_energy) {
  return guarded([&] {
    std::lock_guard<std::mutex> lock(g_mutex);
    try {
      solve(P, M, grid, coords, n, d, h, w, steps, dt, out_grid, out_energy);
    } catch (...) {
      cudaDeviceSynchronize();  // nothing may still be writing to caller-owned outputs
      throw;
    }
  });
}
}
