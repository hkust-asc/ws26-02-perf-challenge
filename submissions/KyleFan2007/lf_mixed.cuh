#pragma once
#include "lf_attention.cuh"
#include <cuda_fp16.h>

// Tensor Core forecast followed by selective FP64 correction. No shape or
// seed tables: alignment, the shared memory budget and data choose the path.
namespace lf_mixed {
inline bool supported(int n, int d) {
    return n>=2048 && n<=16384 && d>=32 && d<=160 && !(n%8) && !(d%8);
}
constexpr int B = 256;
constexpr int slab = 4096;
constexpr int chunk = 4096;
constexpr float tail_scale = 1048576.0f;
inline int parts(int n) { return (n+chunk-1)/chunk; }
inline size_t bytes(int n, int d) {
    if (!supported(n,d)) return 0;
    size_t nd = size_t(n)*d, b = n<slab ? n : slab;
    // Q, packed K and Q, logits, high/low tail weights, partial U, flags,
    // FP64 refined numerator and denominator. b is a multiple of eight.
    return 20*nd + 8*b*n + 8*b*d*parts(n) + 4*b + 8*b*(d+1);
}

static __global__ void split(const double *p, const double *q, int nd, int d,
                             __half *pk, __half *pq) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=nd) return;
    const double x=p[i], y=q[i];
    const __half xh=__double2half(x), yh=__double2half(y);
    const __half xl=__double2half(x-double(__half2float(xh)));
    const __half yl=__double2half(y-double(__half2float(yh)));
    // [lo,hi,hi] dot [hi,lo,hi] contains both first-order residuals.
    int j=i+2*(i/d)*d;
    pk[j]=xl; pk[j+d]=xh; pk[j+2*d]=xh;
    pq[j]=yh; pq[j+d]=yl; pq[j+2*d]=yh;
}

// The largest softmax terms dominate the error. Refine close-to-peak keys
// against the original doubles, and subtract the anchor before narrowing.
// Threads in one warp cooperate on each selected dot product.
template<int Items>
static __global__ __launch_bounds__(B) void normalize(
        const double *p, const double *q, int n, int d, const float *scores,
        __half *high, __half *low, int *retry, double *head, double *denom) {
    __shared__ double maxima[B/32], sums[B/32], tails[B/32];
    __shared__ double partial[B/32][160];
    int row=blockIdx.x, t=threadIdx.x, lane=t&31;
    double accum[5]={}, query[5]={};
    const float *s=scores+size_t(row)*n;
    high+=size_t(row)*n;
    low+=size_t(row)*n;
    q+=size_t(row)*d;
    #pragma unroll
    for(int i=0;i<5;++i) if(lane+32*i<d) query[i]=q[lane+32*i];
    // Scan once for the peak, then stream into half buffers. A dynamically
    // indexed 64-float array would otherwise risk spilling to local memory.
    float mx=-CUDART_INF_F;
    #pragma unroll
    for (int j=0;j<Items;++j) {
        int k=j*B+t;
        if(k<n) mx=fmaxf(mx,s[k]);
    }
    double peak=lf_attn::block_reduce<B,true>(mx,maxima);
    double sum=0, tail=0;
    // Flat, nearly uniform rows are cheaper to recompute once in FP64.
    int selected=0;
    #pragma unroll
    for(int j=0;j<Items;++j) {
        int k=j*B+t;
        if(k<n) selected+=int(double(s[k])-peak>=-6.5);
    }
    __shared__ double counts[B/32];
    if(lf_attn::block_reduce<B,false>(selected,counts)>512.0) {
        for(int j=t;j<n;j+=B) high[j]=low[j]=__float2half_rn(0.0f);
        if(!t) { retry[row]=1; denom[row]=1; }
        if(t<d) head[row*d+t]=0;
        return;
    }
    // Only the small tail uses half-precision products. The sparse head and
    // the shared softmax denominator stay in double precision.
    #pragma unroll 1
    for (int k=t;k-lane<n;k+=B) {
        double delta=k<n ? double(s[k])-peak : -CUDART_INF;
        const bool refine=delta>=-6.5;
        unsigned mask=__ballot_sync(0xffffffffu,refine);
        while(mask) {
            const int target=__ffs(mask)-1;
            const int key=(k-lane)+target;
            double a=0, x[5]={};
            #pragma unroll
            for(int i=0;i<5;++i) {
                const int l=lane+i*32;
                if(l<d) {
                    x[i]=p[size_t(key)*d+l];
                    a=fma(query[i],x[i],a);
                }
            }
            a=lf_attn::warp_reduce<false>(a);
            const double v=__shfl_sync(0xffffffffu,a,0);
            const double w=exp(v-peak);
            #pragma unroll
            for(int i=0;i<5;++i) accum[i]=fma(w,x[i],accum[i]);
            if(lane==target) sum+=w;
            mask&=mask-1;
        }
        float w=refine ? 0.0f : expf(float(delta));
        if(k<n) {
            // w < exp(-6.5), so the scaled value fits in half and even
            // quite small terms can retain their high and residual bits.
            float scaled=w*tail_scale;
            __half wh=__float2half_rn(scaled);
            high[k]=wh;
            low[k]=__float2half_rn(scaled-__half2float(wh));
        }
        sum+=w;
        tail+=w;
    }
    #pragma unroll
    for(int i=0;i<5;++i) if(lane+i*32<d) partial[t/32][lane+i*32]=accum[i];
    sum=lf_attn::block_reduce<B,false>(sum,sums);
    tail=lf_attn::block_reduce<B,false>(tail,tails);
    if(!t) {
        retry[row]=int(!(sum>0.0 && sum<=64.0 && tail<=0.24*sum));
        denom[row]=sum;
    }
    // The block reduction above also synchronizes the partial vectors.
    if(t<d) {
        double hi=0;
        #pragma unroll
        for(int k=0;k<B/32;++k) hi+=partial[k][t];
        head[row*d+t]=hi;
    }
}

static __global__ void finish(const float *u,int d,int rows,int chunks,
                              double *e,int *retry,
                              const double *head,const double *denom){
    const int r=blockIdx.x;
    if (retry[r]) return;
    const double inv=1.0/denom[r];
    double v=0;
    for(int k=threadIdx.x;k<d;k+=32){
        double tail=0;
        for(int c=0;c<chunks;++c) {
            int idx=(c*rows+r)*2*d+k;
            tail+=double(u[idx])+double(u[idx+d]);
        }
        double x=(head[r*d+k]+tail/double(tail_scale))*inv;
        v=fma(x,x,v);
    }
    v=lf_attn::warp_reduce<false>(v);
    if (!threadIdx.x) {
        e[r]=v;
        if(!(v>=8.0 && v<1e9)) retry[r]=1;
    }
}

// One 256-thread block per retry row. Each warp streams every eighth key,
// then the first warp merges the eight online softmax states at a common peak.
static __global__ void retry_rows(const double *p, const double *q,
                                 const int *retry, int n, int d, double *e) {
    const int row = blockIdx.x;
    if (!retry[row]) return;
    constexpr int warps = 8, slots = 5, width = 32 * slots;
    __shared__ double numer[warps][width], peaks[warps], norms[warps];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    double query[slots] = {}, acc[slots] = {};
    #pragma unroll
    for (int a = 0; a < slots; ++a) {
        const int k = lane + 32*a;
        if (k < d) query[a] = q[size_t(row)*d+k];
    }
    double peak = -CUDART_INF, den = 0.0;
    for (int j = wid; j < n; j += warps) {
        double x[slots] = {}, dot = 0.0;
        #pragma unroll
        for (int a = 0; a < slots; ++a) {
            const int k = lane + 32*a;
            if (k < d) {
                x[a] = p[size_t(j)*d+k];
                dot = fma(query[a], x[a], dot);
            }
        }
        dot = lf_attn::warp_reduce<false>(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        // Only one of the two scale factors can differ from one.
        const double scale = exp(-fabs(dot - peak));
        const double prev = dot > peak ? scale : 1.0;
        const double w = dot > peak ? 1.0 : scale;
        den = fma(den, prev, w);
        #pragma unroll
        for (int a = 0; a < slots; ++a)
            acc[a] = fma(x[a], w, acc[a] * prev);
        peak = fmax(peak, dot);
    }
    if (lane == 0) {
        peaks[wid] = peak;
        norms[wid] = den;
    }
    #pragma unroll
    for (int a = 0; a < slots; ++a) {
        const int k = lane + 32*a;
        if (k < d) numer[wid][k] = acc[a];
    }
    __syncthreads();
    if (wid != 0) return;

    const double local = lane < warps ? peaks[lane] : -CUDART_INF;
    double top = lf_attn::warp_reduce<true>(local);
    top = __shfl_sync(0xffffffffu, top, 0);
    const double factor = lane < warps ? exp(local - top) : 0.0;
    double total = lane < warps ? factor * norms[lane] : 0.0;
    total = lf_attn::warp_reduce<false>(total);
    const double inv = 1.0 / __shfl_sync(0xffffffffu, total, 0);
    double merged[slots] = {};
    #pragma unroll
    for (int j = 0; j < warps; ++j) {
        const double f = __shfl_sync(0xffffffffu, factor, j);
        #pragma unroll
        for (int a = 0; a < slots; ++a) {
            const int k = lane + 32*a;
            if (k < d) merged[a] = fma(f, numer[j][k], merged[a]);
        }
    }
    double v = 0.0;
    #pragma unroll
    for (int a = 0; a < slots; ++a) {
        const double x = merged[a] * inv;
        v = fma(x, x, v);
    }
    v = lf_attn::warp_reduce<false>(v);
    if (lane == 0) e[row] = v;
}

inline int run(cublasHandle_t h,cudaStream_t stream,const double *p,const double *m,
               double *e,int n,int d,double *workspace){
    const int nd=n*d, b=n<slab?n:slab;
    double *q=workspace;
    __half *pk=reinterpret_cast<__half*>(q+nd), *pq=pk+3*nd;
    float *s=reinterpret_cast<float*>(pq+3*nd);
    __half *hi=reinterpret_cast<__half*>(s+size_t(b)*n), *lo=hi+size_t(b)*n;
    float *u=reinterpret_cast<float*>(lo+size_t(b)*n);
    int *retry=reinterpret_cast<int*>(u+2*b*d*parts(n));
    double *head=reinterpret_cast<double*>(retry+b), *denom=head+b*d;
    const double scale=1.0/std::sqrt(double(d)),zero=0;
    const float alpha=1.0f,beta=0.0f;
    auto status=cublasSetStream(h,stream);
    if(status) return 10000+int(status);
    status=cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,d,n,d,&scale,m,d,p,d,&zero,q,d);
    if(status) return 10000+int(status);
    split<<<(nd+255)/256,256,0,stream>>>(p,q,nd,d,pk,pq);
    for(int first=0;first<n;first+=b){
        int rows=(n-first<b?n-first:b);
        status=cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,rows,3*d,&alpha,
            pk,CUDA_R_16F,3*d,pq+3*first*d,CUDA_R_16F,3*d,&beta,
            s,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if(status) return 10000+int(status);
        const double *part=q+first*d;
        if(n<=4096) normalize<16><<<rows,B,0,stream>>>(p,part,n,d,s,hi,lo,retry,head,denom);
        else if(n<=8192) normalize<32><<<rows,B,0,stream>>>(p,part,n,d,s,hi,lo,retry,head,denom);
        else if(n<=12288) normalize<48><<<rows,B,0,stream>>>(p,part,n,d,s,hi,lo,retry,head,denom);
        else normalize<64><<<rows,B,0,stream>>>(p,part,n,d,s,hi,lo,retry,head,denom);
        // Reuse the [loP,hiP,hiP] layout. Accumulate low terms separately
        // from the leading product before merging bounded K slices in FP64.
        for(int k=0;k<n;k+=chunk) {
            int width=(n-k<chunk?n-k:chunk);
            float *dst=u+(k/chunk)*rows*2*d;
            const __half *keys=pk+3*k*d;
            status=cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,2*d,rows,width,&alpha,
                keys,CUDA_R_16F,3*d,hi+k,CUDA_R_16F,n,&beta,
                dst,CUDA_R_32F,2*d,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if(status) return 10000+int(status);
            status=cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,d,rows,width,&alpha,
                keys+d,CUDA_R_16F,3*d,lo+k,CUDA_R_16F,n,&alpha,
                dst,CUDA_R_32F,2*d,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if(status) return 10000+int(status);
        }
        finish<<<rows,32,0,stream>>>(u,d,rows,parts(n),e+first,retry,head,denom);
        retry_rows<<<rows,B,0,stream>>>(p,part,retry,n,d,e+first);
    }
    return int(cudaGetLastError());
}
}
