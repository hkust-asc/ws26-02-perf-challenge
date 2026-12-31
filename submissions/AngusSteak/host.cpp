// CPU side of the transfers: threaded copies between caller arrays and pinned staging.
#include "host.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
constexpr long kPiece = 32768;  // elements per scheduling unit
long pieces(size_t n) { return (long)((n + kPiece - 1) / kPiece); }
}  // namespace

void host_copy(double* dst, const double* src, size_t n) {
  const long m = pieces(n);
#pragma omp parallel for schedule(static) if (m > 1)
  for (long p = 0; p < m; ++p) {
    const size_t o = p * kPiece;
    std::memcpy(dst + o, src + o, sizeof(double) * std::min<size_t>(kPiece, n - o));
  }
}

double host_narrow(float* dst, const double* src, size_t n) {
  const long m = pieces(n);
  double top = 0.0;
#pragma omp parallel for schedule(static) reduction(max : top) if (m > 1)
  for (long p = 0; p < m; ++p) {
    const size_t o = p * kPiece, len = std::min<size_t>(kPiece, n - o);
    double t = 0.0;
#pragma omp simd reduction(max : t)
    for (size_t i = o; i < o + len; ++i) {
      const double a = std::fabs(src[i]);
      t = a > t ? a : t;
      dst[i] = (float)src[i];
    }
    top = std::max(top, t);
  }
  return top;
}

void host_widen(double* dst, const float* src, size_t n) {
  const long m = pieces(n);
#pragma omp parallel for schedule(static) if (m > 1)
  for (long p = 0; p < m; ++p) {
    const size_t o = p * kPiece, len = std::min<size_t>(kPiece, n - o);
#pragma omp simd
    for (size_t i = o; i < o + len; ++i) dst[i] = src[i];
  }
}
