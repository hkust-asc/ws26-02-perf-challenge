#pragma once
// The output is in a after an even number of steps and in b after an odd count.
// a and b must be distinct contiguous FP64 device arrays on stream's device.
#include <cuda_runtime.h>
#include <cmath>

namespace lf_diffusion {

// Degree-23 odd Chebyshev interpolant on [-1.6,1.6], expressed as
// x * (p(x^4) + x^2 q(x^4)) for two independent FP64 FMA chains.
__device__ __forceinline__ double reaction(double x) {
    if (fabs(x)>1.6) return -0.1*tanh(x)+0.05*sin(x);
    const double z=x*x, w=z*z;
    double p = -6.706271840478713e-7;
    double q =  3.7617778187648835e-8;
    p = fma(p,w,-2.865257243184942e-5);
    q = fma(q,w, 5.5375827136413314e-6);
    p = fma(p,w,-3.243036376709331e-4);
    q = fma(q,w, 1.0739079002409771e-4);
    p = fma(p,w,-2.177584643463207e-3);
    q = fma(q,w, 8.641731247403068e-4);
    p = fma(p,w,-1.291635845106342e-2);
    q = fma(q,w, 5.384580484816795e-3);
    p = fma(p,w,-4.999999985600755e-2);
    q = fma(q,w, 2.4999983742409165e-2);
    return x*fma(q,z,p);
}

template<bool Approx>
__device__ __forceinline__ double update(
    double mid, double up, double down, double left, double right, double dt) {
    const double lap = (up + down + left + right) - 4.0 * mid;
    const double rhs = Approx ? 0.2 * lap + reaction(mid)
                              : 0.2 * lap - 0.1 * tanh(mid) + 0.05 * sin(mid);
    return mid + dt * rhs;
}

// Also covers thin grids, tails, very long integrations and nonstandard dt.
template<bool Approx>
static __global__ void single(const double* __restrict__ src,
                              double* __restrict__ dst, int h, int w, double dt) {
    const int x = int(blockIdx.x) * 32 + threadIdx.x;
    const int y = int(blockIdx.y) * 8 + threadIdx.y;
    if (y >= h || x >= w) return;
    const int i = y*w + x;
    dst[i] = update<Approx>(src[i], src[y ? i-w : i+(h-1)*w],
                            src[y+1<h ? i+w : x], src[x ? i-1 : i+w-1],
                            src[x+1<w ? i+1 : i-w+1], dt);
}

constexpr int TW = 64, TH = 32, T = 3;
// Round the horizontal halo width to a pair. Top and bottom require 3 rows.
constexpr int HX = 4, OX = TW-2*HX, OY = TH-2*T;

__device__ __forceinline__ int periodic(int x, int size) {
    // Each dimension is at least as large as one tile in this path.
    return x < 0 ? x + size : (x >= size ? x - size : x);
}

// One thread keeps a 2x2 group in registers. Store its four values only
// between steps. At tile edges the neighbor masks wrap inside the tile;
// the overlap discarded on output is at least the number of steps, so none
// of these artificial boundary values can reach a kept cell.
template<bool Paired>
static __global__ __launch_bounds__(512) void triple(const double* __restrict__ src,
                              double* __restrict__ dst, int h, int w, double dt) {
    __shared__ __align__(16) double tile[2][TH*TW];
    const int x = int(threadIdx.x)*2, y = int(threadIdx.y)*2;
    const int gx = int(blockIdx.x)*OX + x - HX;
    const int gy = int(blockIdx.y)*OY + y - T;
    const int x0 = periodic(gx,w);
    const int j0 = periodic(gy,h)*w;
    const int j1 = periodic(gy+1,h)*w;
    double a, b, c, d;
    if (Paired) {
        double2 ab = *reinterpret_cast<const double2*>(src + j0 + x0);
        double2 cd = *reinterpret_cast<const double2*>(src + j1 + x0);
        a=ab.x; b=ab.y; c=cd.x; d=cd.y;
    } else {
        const int x1 = periodic(gx+1,w);
        a=src[j0+x0]; b=src[j0+x1]; c=src[j1+x0]; d=src[j1+x1];
    }
    const int base = y*TW + x;
    const int top = ((y-1)&(TH-1))*TW + x;
    const int bot = ((y+2)&(TH-1))*TW + x;
    const int lhs = y*TW + ((x-1)&(TW-1));
    const int rhs = y*TW + ((x+2)&(TW-1));
    #pragma unroll
    for (int t=0; t<T; ++t) {
        double *s = tile[t&1];
        *reinterpret_cast<double2*>(s+base) = make_double2(a,b);
        *reinterpret_cast<double2*>(s+base+TW) = make_double2(c,d);
        __syncthreads();
        const double na = update<true>(a, s[top], c, s[lhs], b, dt);
        const double nb = update<true>(b, s[top+1], d, a, s[rhs], dt);
        const double nc = update<true>(c, a, s[bot], s[lhs+TW], d, dt);
        const double nd = update<true>(d, b, s[bot+1], c, s[rhs+TW], dt);
        a=na; b=nb; c=nc; d=nd;
    }
    if (x < HX || x >= TW-HX || gx >= w) return;
    if (y >= T && y < TH-T && gy < h) {
        if (Paired) *reinterpret_cast<double2*>(dst+gy*w+gx)=make_double2(a,b);
        else {
            dst[gy*w+gx]=a;
            if (gx+1<w) dst[gy*w+gx+1]=b;
        }
    }
    if (y+1 >= T && y+1 < TH-T && gy+1 < h) {
        if (Paired) *reinterpret_cast<double2*>(dst+(gy+1)*w+gx)=make_double2(c,d);
        else {
            dst[(gy+1)*w+gx]=c;
            if (gx+1<w) dst[(gy+1)*w+gx+1]=d;
        }
    }
}

} // namespace lf_diffusion

static inline int lf_stencil(double* a, double* b, int H, int W,
                             int steps, double dt, cudaStream_t stream, bool fast=true) {
    using namespace lf_diffusion;
    if (H<=0 || W<=0 || steps<0 || (long long)H*W>2147483647LL)
        return int(cudaErrorInvalidValue);
    const bool use_fit = fast && dt>=0 && dt<=0.25 && dt*steps<=32.0;
    const bool pair_ok = W%2==0 && !((reinterpret_cast<size_t>(a) |
                                      reinterpret_cast<size_t>(b)) & 15);
    const dim3 blocks((W+OX-1)/OX, (H+OY-1)/OY);
    const dim3 plain((W+31)/32, (H+7)/8);
    while (steps>0) {
        if (use_fit && steps>=T && H>=TH && W>=TW) {
            if (pair_ok) triple<true><<<blocks,dim3(32,16),0,stream>>>(a,b,H,W,dt);
            else triple<false><<<blocks,dim3(32,16),0,stream>>>(a,b,H,W,dt);
            steps-=T;
        } else {
            if (use_fit) single<true><<<plain,dim3(32,8),0,stream>>>(a,b,H,W,dt);
            else single<false><<<plain,dim3(32,8),0,stream>>>(a,b,H,W,dt);
            --steps;
        }
        const cudaError_t e = cudaGetLastError();
        if (e!=cudaSuccess) return int(e);
        double* tmp=a; a=b; b=tmp;
    }
    return 0;
}
