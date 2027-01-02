#include "lf_mixed.cuh"
#include "lf_stencil.cuh"
#include "lf_float.cuh"
#include <algorithm>
#include <climits>
#include <cstring>
#include <cstdint>

namespace {
#define LF_CUDA(call) do { cudaError_t err_=(call); if(err_!=cudaSuccess) return int(err_); } while(0)

// Persistent scratch can grow between calls. Every input is uploaded anew,
// both result buffers belong to this invocation, and no result is memoized.
struct Heap {
    void *ptr=nullptr;
    size_t capacity=0;
    bool host;
    explicit Heap(bool h=false):host(h){}
    int reserve(size_t n) {
        if(n<=capacity) return 0;
        if(ptr) {
            LF_CUDA(host ? cudaFreeHost(ptr) : cudaFree(ptr));
            ptr=nullptr; capacity=0;
        }
        LF_CUDA(host ? cudaMallocHost(&ptr,n) : cudaMalloc(&ptr,n));
        capacity=n;
        return 0;
    }
    ~Heap() { if(ptr) { if(host) cudaFreeHost(ptr); else cudaFree(ptr); } }
};

static __global__ void from_wire(const float *in, double *out, int cells) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<cells) out[i]=double(in[i]);
}

static __global__ void to_wire(const double *in, float *out, int cells) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<cells) out[i]=float(in[i]);
}

// Match equal linear indices within each warp. A warp issues at most one
// atomic per distinct cell, including in the final partial warp.
static __global__ void deposit(const int *indices, const double *energy,
                               double *grid, int n) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned active=__ballot_sync(0xffffffffu,t<n);
    if(t>=n) return;
    int ix=indices[t], lane=threadIdx.x&31;
    const double v=energy[t];
    const unsigned peers=__match_any_sync(active,ix);
    int lead=__ffs(peers)-1;
    double sum=v;
    if(peers&(peers-1)) {
        sum=0;
        for(unsigned todo=peers;todo;todo&=todo-1)
            sum+=__shfl_sync(peers,v,__ffs(todo)-1);
    }
    if(lane==lead) atomicAdd(grid+ix,sum);
}

struct Session {
    cudaStream_t compute=nullptr,transfer=nullptr;
    cudaEvent_t field_ready=nullptr,energy_ready=nullptr;
    static constexpr int chunks=8;
    cudaEvent_t arrived[chunks]{};
    cublasHandle_t blas=nullptr;
    Heap features, fields, work, staging{true}, wire{true};
    int device=-1;
    int init() {
        int current;
        LF_CUDA(cudaGetDevice(&current));
        if(device>=0) return current==device ? 0 : int(cudaErrorInvalidDevice);
        if(!compute) LF_CUDA(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking));
        if(!transfer) LF_CUDA(cudaStreamCreateWithFlags(&transfer,cudaStreamNonBlocking));
        if(!field_ready) LF_CUDA(cudaEventCreateWithFlags(&field_ready,cudaEventDisableTiming));
        if(!energy_ready) LF_CUDA(cudaEventCreateWithFlags(&energy_ready,cudaEventDisableTiming));
        for(auto &event:arrived)
            if(!event) LF_CUDA(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
        if(!blas) {
            const auto status=cublasCreate(&blas);
            if(status) return 10000+int(status);
        }
        device=current;
        return 0;
    }
    ~Session() {
        for(auto event:arrived) if(event) cudaEventDestroy(event);
        if(blas) cublasDestroy(blas);
        if(field_ready) cudaEventDestroy(field_ready);
        if(energy_ready) cudaEventDestroy(energy_ready);
        if(compute) cudaStreamDestroy(compute);
        if(transfer) cudaStreamDestroy(transfer);
    }
    // Stage disjoint stripes into the now-idle page-locked input buffer.
    // Overlap the CPU's conversion of one stripe with the following DMA.
    int download(double *last,float *packed,double *out,int cells) {
        auto *host=static_cast<float*>(wire.ptr);
        if(last) {
            to_wire<<<(cells-1)/256+1,256,0,compute>>>(last,packed,cells);
            LF_CUDA(cudaGetLastError());
        }
        const int count=std::min(chunks,cells/262144);
        const int span=(cells-1)/count+1;
        for(int j=0;j<count;++j) {
            int first=j*span, len=std::min(span,cells-first);
            LF_CUDA(cudaMemcpyAsync(host+first,packed+first,size_t(len)*4,
                                    cudaMemcpyDeviceToHost,compute));
            LF_CUDA(cudaEventRecord(arrived[j],compute));
        }
        int overflow=0;
        for(int j=0;j<count;++j) {
            LF_CUDA(cudaEventSynchronize(arrived[j]));
            int first=j*span, len=std::min(span,cells-first);
            #pragma omp parallel for simd num_threads(4) reduction(|:overflow)
            for(int k=0;k<len;++k) {
                float x=host[first+k];
                overflow|=int(!std::isfinite(x));
                out[first+k]=double(x);
            }
        }
        if(overflow && !last) return int(cudaErrorInvalidValue);
        if(overflow) LF_CUDA(cudaMemcpyAsync(out,last,size_t(cells)*8,
                                              cudaMemcpyDeviceToHost,compute));
        return 0;
    }
    int launch(const double *p,const double *m,const double *grid,const int64_t *xy,
               int n,int d,int h,int w,int steps,double dt,
               double *output,double *energy,int mode) {
        const bool fast=mode!=0;
        const int cells=h*w;
        const size_t np=size_t(n)*d, nm=size_t(d)*d;
        const size_t nf=np+nm;
        const size_t wire_bytes=nf*8+size_t(n)*4;
        const size_t grid_bytes=size_t(cells)*8;
        const bool short_horizon=dt>=0 && dt<=0.25 && dt*steps<=10.0;
        const bool consider_mixed=fast && short_horizon && lf_mixed::supported(n,d);
        const bool consider_pack=fast && short_horizon && cells>=65536 && dt>0 && steps>0;
        // Very small dt can round an entire update to zero in FP32.
        // Keep FP64 for long horizons, densely deposited or unbounded fields.
        const bool consider_float=mode==1 && consider_pack && cells>=524288
            && steps>=8 && steps<=160 && dt>=0.025 && dt<=0.125
            && d<=160 && n<=cells/32;
        int rc;
        if((rc=init()) || (rc=features.reserve((nf+size_t(n))*8+size_t(n)*4))
           || (rc=fields.reserve(grid_bytes*2)) || (rc=staging.reserve(wire_bytes))
           || (rc=wire.reserve(grid_bytes))) return rc;
        auto *pa=static_cast<double*>(features.ptr);
        auto *ma=pa+np;
        auto *e=ma+nm;
        auto *ix=reinterpret_cast<int*>(e+n);
        auto *host=static_cast<double*>(staging.ptr);
        auto *indices=reinterpret_cast<int*>(host+nf);
        auto *a=static_cast<double*>(fields.ptr);
        auto *b=a+cells;
        double p2=0.0,m2=0.0;
        int bad=0;
        // Scan while staging, to identify high scale or near-uniform inputs.
        if(consider_mixed || consider_float) {
            #pragma omp parallel for simd if(np>65536) num_threads(4) reduction(+:p2) reduction(|:bad)
            for(long long i=0;i<(long long)np;++i) {
                const double x=p[i];host[i]=x;
                bad|=int(!(std::abs(x)<=7.0)); p2+=x*x;
            }
            for(size_t i=0;i<nm;++i) {
                const double x=m[i];host[np+i]=x;
                bad|=int(!(std::abs(x)<=4.0)); m2+=x*x;
            }
        } else {
            std::memcpy(host,p,np*8);
            std::memcpy(host+np,m,nm*8);
        }
        // Entries with flat attention receive a full double-precision pass.
        const double rough_sigma=(p2/np)*std::sqrt(m2/nm*d);
        bool mixed=consider_mixed && !bad && rough_sigma>=3.25 && rough_sigma<=8.0;
        // Preserve legacy's accumulation order when cheap, and when a
        // negative deposit site could cancel a large contribution.
        bool sensitive=np<=4096;
        for(int i=0;i<n;++i) {
            int64_t r=xy[2*i], c=xy[2*i+1];
            if(r<0 || r>=h || c<0 || c>=w) return int(cudaErrorInvalidValue);
            indices[i]=int(r*w+c);
            if(grid[indices[i]] < -2.0) sensitive=true;
        }
        mixed &= !sensitive;
        const size_t scratch=mixed ? lf_mixed::bytes(n,d) : lf_attention_bytes(n,d);
        if((rc=work.reserve(scratch))) return rc;
        LF_CUDA(cudaMemcpyAsync(pa,host,8*nf,cudaMemcpyHostToDevice,compute));
        LF_CUDA(cudaMemcpyAsync(ix,indices,4*size_t(n),cudaMemcpyHostToDevice,compute));
        auto *buf=static_cast<double*>(work.ptr);
        rc=mixed ? lf_mixed::run(blas,compute,pa,ma,e,n,d,buf)
                 : lf_attention(blas,compute,pa,ma,e,n,d,buf,sensitive);
        if(rc) return rc;
        LF_CUDA(cudaEventRecord(energy_ready,compute));

        // Pack bounded grid data while attention runs. Convert back before
        // depositing particle energies so collisions accumulate in FP64.
        int wide=0, outside=0;
        if(consider_pack) {
            auto *pack=static_cast<float*>(wire.ptr);
            #pragma omp parallel for simd if(cells>131072) num_threads(4) reduction(|:wide,outside)
            for(int i=0;i<cells;++i) {
                double x=grid[i];
                wide|=int(!(std::abs(x)<=2.0));
                outside|=int(!(std::abs(x)<=1.6));
                pack[i]=float(x);
            }
        }
        if(consider_pack && !wide) {
            auto *packed=reinterpret_cast<float*>(b);
            LF_CUDA(cudaMemcpyAsync(packed,wire.ptr,grid_bytes/2,cudaMemcpyHostToDevice,transfer));
            from_wire<<<(cells-1)/256+1,256,0,transfer>>>(packed,a,cells);
            LF_CUDA(cudaGetLastError());
        } else {
            std::memcpy(wire.ptr,grid,grid_bytes);
            LF_CUDA(cudaMemcpyAsync(a,wire.ptr,grid_bytes,cudaMemcpyHostToDevice,transfer));
        }
        LF_CUDA(cudaEventRecord(field_ready,transfer));
        LF_CUDA(cudaStreamWaitEvent(compute,field_ready,0));
        LF_CUDA(cudaStreamWaitEvent(transfer,energy_ready,0));
        LF_CUDA(cudaMemcpyAsync(energy,e,8*size_t(n),cudaMemcpyDeviceToHost,transfer));
        deposit<<<(n-1)/256+1,256,0,compute>>>(ix,e,a,n);
        LF_CUDA(cudaGetLastError());
        // At long horizons avoid large, dense deposits, where repeated
        // FP32 rounding on a high plateau can accumulate coherently.
        const bool low_load = steps<=96 || (np<=size_t(cells)/4 && p2<=0.5*cells);
        if(consider_float && low_load && !bad && !outside && !sensitive) {
            // Two float grids fit in one idle double buffer. Keep the
            // FP64 post-deposit field intact until the conversion finishes.
            auto *src=reinterpret_cast<float*>(b);
            auto *dst=src+cells;
            to_wire<<<(cells-1)/256+1,256,0,compute>>>(a,src,cells);
            LF_CUDA(cudaGetLastError());
            rc=lf_float_stencil(src,dst,h,w,steps,dt,compute);
            if(rc) return rc;
            return download(nullptr,(steps&1)?dst:src,output,cells);
        }
        if(steps && dt!=0) {
            rc=lf_stencil(a,b,h,w,steps,dt,compute,fast);
            if(rc) return rc;
        }
        double *last=(dt!=0 && (steps&1)) ? b : a;
        if(consider_pack && !wide && cells>=524288)
            return download(last,reinterpret_cast<float*>(last==a?b:a),output,cells);
        LF_CUDA(cudaMemcpyAsync(output,last,grid_bytes,cudaMemcpyDeviceToHost,compute));
        return 0;
    }
};
}

extern "C" int lf_solve(const double *p,const double *m,const double *grid,
                         const int64_t *xy,int n,int d,int h,int w,int steps,
                         double dt,double *output,double *energy,int fast) {
    if(n<1 || d<1 || h<1 || w<1 || steps<0 || n>INT_MAX/2 ||
       1LL*h*w>INT_MAX-128 || 1LL*d*(n+0LL+d)>INT_MAX ||
       (h+7)/8>65535) return int(cudaErrorInvalidValue);
    static thread_local Session session;
    int rc=session.launch(p,m,grid,xy,n,d,h,w,steps,dt,output,energy,fast);
    // Ensure no asynchronous operation outlives borrowed NumPy buffers,
    // even when a later enqueue fails.
    int a=session.compute ? int(cudaStreamSynchronize(session.compute)) : 0;
    int b=session.transfer ? int(cudaStreamSynchronize(session.transfer)) : 0;
    return rc?rc:(a?a:b);
}
