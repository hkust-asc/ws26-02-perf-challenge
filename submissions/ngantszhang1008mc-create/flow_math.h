#pragma once
#include <cmath>

#ifdef __CUDACC__
#define FLOW_INLINE __host__ __device__ __forceinline__
#else
#define FLOW_INLINE inline
#endif

// A large cancellation can make even FP64 GEMM change the winner.
// Match both rounding points in the scalar product and its summation order.
FLOW_INLINE double ordered_score(const double* pi, const double* pj, const double* m,
                                 int d, double root_d) {
    double s = 0;
    for (int a = 0; a < d; ++a) {
        for (int b = 0; b < d; ++b) {
            const double v = pi[a] * m[a*d+b];
#ifdef __CUDA_ARCH__
            s = __dadd_rn(s, __dmul_rn(v, pj[b]));
#else
            s += v * pj[b];  // host build disables multiply-add contraction
#endif
        }
    }
    return s / root_d;
}

// Keep a single copy of the less common math-library path in each kernel.
#ifdef __CUDACC__
static __host__ __device__ __noinline__
#else
inline
#endif
double wide_reaction(double x) {
    return -0.1 * tanh(x) + 0.05 * sin(x);
}

// Interpolate (-0.1 tanh(x) + 0.05 sin(x)) / x at 13 Chebyshev nodes
// in z = x*x on [0, 1.6^2]. Never extrapolate into the deposited peaks.
FLOW_INLINE double reaction(double x) {
    if (fabs(x) > 1.6) return wide_reaction(x);
    const double z = x * x;
    double p = -1.0349595252606837e-08;
    p = p * z + 1.9775386002460036e-07;
    p = p * z - 1.7554570436484786e-06;
    p = p * z + 9.7630106070979428e-06;
    p = p * z - 3.9100212916066527e-05;
    p = p * z + 1.2447347495589249e-04;
    p = p * z - 3.4296292652373641e-04;
    p = p * z + 8.776129136097529e-04;
    p = p * z - 2.1837343752835661e-03;
    p = p * z + 5.386245228233214e-03;
    p = p * z - 1.2916592077700784e-02;
    p = p * z + 2.4999996642154392e-02;
    p = p * z - 4.9999999974645576e-02;
    return x * p;
}

FLOW_INLINE double advance(double x, double up, double down, double left,
                           double right, double dt) {
    const double lap = up + down + left + right - 4.0 * x;
    return x + dt * (0.2 * lap + reaction(x));
}
