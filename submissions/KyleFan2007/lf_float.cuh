#pragma once
// Optional mixed-precision diffusion. The caller must separately validate
// FP32 range/conditioning and handle both grid casts. No input data cached.
// Result in a for even steps, b for odd. Buffers must be distinct.
#include <cuda_runtime.h>
#include <cmath>

namespace lf_diffusion_f32 {

// Degree-19 odd Chebyshev interpolation on [-1.6,1.6]. A shifted basis
// in x^2 limits cancellation in the Horner recurrence in single precision.
__device__ __forceinline__ float react(float x) {
    if (fabsf(x)>1.6f) return fmaf(-0.1f,tanhf(x),0.05f*sinf(x));
    const float z=fmaf(x,x,-1.375f);
    float t=4.96972689e-07f;
    t=fmaf(t,z,-1.43744444e-06f);
    t=fmaf(t,z, 3.68947258e-06f);
    t=fmaf(t,z,-1.56723927e-05f);
    t=fmaf(t,z, 6.26317778e-05f);
    t=fmaf(t,z,-0.000238988097f);
    t=fmaf(t,z, 0.000908829505f);
    t=fmaf(t,z,-0.00316436659f);
    t=fmaf(t,z, 0.00673767738f);
    t=fmaf(t,z,-0.0310610812f);
    return x*t;
}

__device__ __forceinline__ float update(
    float mid, float up, float down, float left, float right, float dt) {
    const float lap = ((up+down)+(left+right))-4.0f*mid;
    return fmaf(dt,fmaf(0.2f,lap,react(mid)),mid);
}

static __global__ void single(const float* __restrict__ src,
                              float* __restrict__ dst, int h, int w, float dt) {
    const int x = int(blockIdx.x) * 32 + threadIdx.x;
    const int y = int(blockIdx.y) * 8 + threadIdx.y;
    if (y >= h || x >= w) return;
    const int i = y*w + x;
    dst[i] = update(src[i], src[y ? i-w : i+(h-1)*w],
                            src[y+1<h ? i+w : x], src[x ? i-1 : i+w-1],
                            src[x+1<w ? i+1 : i-w+1], dt);
}

constexpr int TW = 64, TH = 32;

__device__ __forceinline__ int periodic(int x, int size) {
    // Each dimension is at least as large as one tile in this path.
    return x < 0 ? x + size : (x >= size ? x - size : x);
}

// One thread keeps a 2x2 group in registers. Store its four values only
// between steps. At tile edges the neighbor masks wrap inside the tile;
// the overlap discarded on output is at least the number of steps, so none
// of these artificial boundary values can reach a kept cell.
template<int T, bool Paired>
static __global__ __launch_bounds__(512) void temporal(const float* __restrict__ src,
                              float* __restrict__ dst, int h, int w, float dt) {
    constexpr int HX = T+1, OX = TW-2*HX, OY = TH-2*T;
    __shared__ __align__(8) float tile[2][TH*TW];
    const int x = int(threadIdx.x)*2, y = int(threadIdx.y)*2;
    const int gx = int(blockIdx.x)*OX + x - HX;
    const int gy = int(blockIdx.y)*OY + y - T;
    const int x0 = periodic(gx,w);
    const int j0 = periodic(gy,h)*w;
    const int j1 = periodic(gy+1,h)*w;
    float a, b, c, d;
    if (Paired) {
        float2 ab = *reinterpret_cast<const float2*>(src + j0 + x0);
        float2 cd = *reinterpret_cast<const float2*>(src + j1 + x0);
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
        float *s = tile[t&1];
        *reinterpret_cast<float2*>(s+base) = make_float2(a,b);
        *reinterpret_cast<float2*>(s+base+TW) = make_float2(c,d);
        __syncthreads();
        const float na = update(a, s[top], c, s[lhs], b, dt);
        const float nb = update(b, s[top+1], d, a, s[rhs], dt);
        const float nc = update(c, a, s[bot], s[lhs+TW], d, dt);
        const float nd = update(d, b, s[bot+1], c, s[rhs+TW], dt);
        a=na; b=nb; c=nc; d=nd;
    }
    if (x < HX || x >= TW-HX || gx >= w) return;
    if (y >= T && y < TH-T && gy < h) {
        if (Paired) *reinterpret_cast<float2*>(dst+gy*w+gx)=make_float2(a,b);
        else {
            dst[gy*w+gx]=a;
            if (gx+1<w) dst[gy*w+gx+1]=b;
        }
    }
    if (y+1 >= T && y+1 < TH-T && gy+1 < h) {
        if (Paired) *reinterpret_cast<float2*>(dst+(gy+1)*w+gx)=make_float2(c,d);
        else {
            dst[(gy+1)*w+gx]=c;
            if (gx+1<w) dst[(gy+1)*w+gx+1]=d;
        }
    }
}


template<int T>
static inline void launch(float* a, float* b, int h, int w, float dt,
                          cudaStream_t stream, bool paired) {
    constexpr int ox = TW-2*(T+1), oy = TH-2*T;
    const dim3 blocks((w+ox-1)/ox,(h+oy-1)/oy);
    if (paired) temporal<T,true><<<blocks,dim3(32,16),0,stream>>>(a,b,h,w,dt);
    else temporal<T,false><<<blocks,dim3(32,16),0,stream>>>(a,b,h,w,dt);
}

} // namespace lf_diffusion_f32

static inline int lf_float_stencil(float* a, float* b, int H, int W,
                                   int steps, double dt, cudaStream_t stream) {
    using namespace lf_diffusion_f32;
    if (H<=0 || W<=0 || steps<0 || (long long)H*W>2147483647LL)
        return int(cudaErrorInvalidValue);
    const bool paired = W%2==0 && !((reinterpret_cast<size_t>(a) |
                                     reinterpret_cast<size_t>(b)) & 7);
    const dim3 plain((W+31)/32, (H+7)/8);
    const bool tiles = H>=TH && W>=TW;
    while (steps>0) {
        if (tiles && steps>=5) {
            launch<5>(a,b,H,W,float(dt),stream,paired);
            steps-=5;
        } else if (tiles && steps>=3) {
            launch<3>(a,b,H,W,float(dt),stream,paired);
            steps-=3;
        } else {
            single<<<plain,dim3(32,8),0,stream>>>(a,b,H,W,float(dt));
            --steps;
        }
        const cudaError_t err = cudaGetLastError();
        if (err!=cudaSuccess) return int(err);
        float* tmp=a; a=b; b=tmp;
    }
    return 0;
}
