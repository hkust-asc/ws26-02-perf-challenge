#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

// =======================================================================
// Kernel 1: matmul
// =======================================================================
namespace kernel_matmul
{
constexpr int BlockM = 64;
constexpr int BlockN = 64;
constexpr int BlockK = 32;
constexpr int ThreadM = 4;
constexpr int ThreadN = 4;
constexpr int num_thread = 256; 

__global__ void cuda_matmul(const double* A, const double* B, double* output, int M, int N, int K)
{
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int flatten_id = ty * blockDim.x + tx;

    int blocky = blockIdx.y * BlockM;
    int blockx = blockIdx.x * BlockN;
    int localy = blocky + ty * ThreadM;
    int localx = blockx + tx * ThreadN;

    __shared__ double As[BlockM][BlockK + 1];
    __shared__ double Bs[BlockK][BlockN + 1];
    double accum[ThreadM][ThreadN] = {0.0};

    int num_steps = (K + BlockK - 1) / BlockK;
    constexpr int epoch1 = (BlockM * BlockK + num_thread - 1) / num_thread;
    constexpr int epoch2 = (BlockN * BlockK + num_thread - 1) / num_thread;

    for (int step = 0; step < num_steps; step++) {
        int offsetk = step * BlockK;

        #pragma unroll
        for (int i = 0; i < epoch1; i++) {
            int flat_idx = i * num_thread + flatten_id;
            int row = flat_idx / BlockK;
            int col = flat_idx % BlockK;
            int global_row = blocky + row;
            int global_col = offsetk + col;
            
            if(row < BlockM)
            {
                As[row][col] = (global_row < M && global_col < K) ? (double)A[global_row * K + global_col] : 0;
            }
        }

        #pragma unroll
        for (int i = 0; i < epoch2; i++) {
            int flat_idx = i * num_thread + flatten_id;
            int row = flat_idx / BlockN;
            int col = flat_idx % BlockN;
            int global_row = offsetk + row;
            int global_col = blockx + col;
            
            if(row < BlockK)
            {
                Bs[row][col] = (global_row < K && global_col < N) ? (double)B[global_row * N + global_col] : 0;
            }
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BlockK; k++) {
            #pragma unroll
            for (int m = 0; m < ThreadM; m++) {
                double a_val = As[ty * ThreadM + m][k];
                #pragma unroll
                for (int n = 0; n < ThreadN; n++) {
                    accum[m][n] += a_val * Bs[k][tx * ThreadN + n];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < ThreadM; m++) {
        #pragma unroll
        for (int n = 0; n < ThreadN; n++) {
            int global_row = localy + m;
            int global_col = localx + n;

            if (global_row < M && global_col < N) {
                output[global_row * N + global_col] = (double)accum[m][n];
            }
        }
    }
}
}

// =======================================================================
// Kernel 2: flash attention
// =======================================================================
namespace kernel_fa
{
constexpr int BC = 32;
constexpr int TILE_D = 32;
constexpr int WARPS = 8;
constexpr int MAX_D = 512;
constexpr int COLS = MAX_D / 32;

__device__ __forceinline__ double warp_max(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ double warp_sum(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__global__ void flash_attention_energy(
    const double* __restrict__ Q,
    const double* __restrict__ P,
    double* __restrict__ energy,
    int N, int D, double scale)
{
    __shared__ double KV[BC][TILE_D + 1];
    __shared__ double Qrow[WARPS][TILE_D + 1];
    __shared__ double Pt[WARPS][BC];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * WARPS + warp;
    bool row_ok = (r < N);

    int dc[COLS];
    #pragma unroll
    for (int c = 0; c < COLS; c++) dc[c] = lane + c * 32;

    double m = -INFINITY, l = 0.0, O[COLS] = {0.0};

    for (int kv0 = 0; kv0 < N; kv0 += BC) {
        double s = 0.0;

        for (int d_tile = 0; d_tile < D; d_tile += TILE_D) {
            if (row_ok && (d_tile + lane) < D)
                Qrow[warp][lane] = Q[r * D + d_tile + lane];
            else
                Qrow[warp][lane] = 0.0;

            for (int e = threadIdx.x; e < BC * TILE_D; e += blockDim.x) {
                int k = e / TILE_D, d = e % TILE_D, g = kv0 + k;
                KV[k][d] = (g < N && (d_tile + d) < D) ? P[g * D + d_tile + d] : 0.0;
            }
            __syncthreads();

            if (row_ok) {
                double partial_s = 0.0;
                #pragma unroll
                for (int d = 0; d < TILE_D; d++) partial_s += Qrow[warp][d] * KV[lane][d];
                s += partial_s;
            }
            __syncthreads();
        }

        s *= scale;
        if (row_ok && kv0 + lane >= N) s = -INFINITY;

        if (row_ok) {
            double mn = fmax(m, warp_max(s));
            double corr = exp(m - mn);
            double p = exp(s - mn);
            l = l * corr + warp_sum(p);
            m = mn;

            Pt[warp][lane] = p;
            __syncwarp();

            #pragma unroll
            for (int c = 0; c < COLS; c++) O[c] *= corr;

            for (int d_tile = 0; d_tile < D; d_tile += TILE_D) {
                for (int e = threadIdx.x; e < BC * TILE_D; e += blockDim.x) {
                    int k = e / TILE_D, d = e % TILE_D, g = kv0 + k;
                    KV[k][d] = (g < N && (d_tile + d) < D) ? P[g * D + d_tile + d] : 0.0;
                }
                __syncthreads();

                #pragma unroll
                for (int c = 0; c < COLS; c++) {
                    if (dc[c] >= d_tile && dc[c] < d_tile + TILE_D) {
                        int local_d = dc[c] - d_tile;
                        double sum_u = 0.0;
                        #pragma unroll
                        for (int k = 0; k < BC; k++) sum_u += Pt[warp][k] * KV[k][local_d];
                        O[c] += sum_u;
                    }
                }
                __syncthreads();
            }
        }
    }

    if (row_ok) {
        double part = 0.0;
        #pragma unroll
        for (int c = 0; c < COLS; c++)
            if (dc[c] < D) { double u = O[c] / l; part += u * u; }
        double e = warp_sum(part);
        if (lane == 0) energy[r] = e;
    }
}
};

// =======================================================================
// Kernel 3: index_add
// =======================================================================
namespace kernel_index_add
{

constexpr int BlockM = 32;

__global__ void cuda_index_add(long long* index, double* energy, double* grid, int N, int gridM, int gridN)
{
    int id = threadIdx.x + blockIdx.x * blockDim.x;

    int y; 
    int x;
    double e;
    if(id < N)
    {
        y = index[id * 2];
        x = index[id * 2 + 1]; //partial coalescing
        e = energy[id];

        atomicAdd(&grid[y * gridN + x],e);
    }
}

}

// =======================================================================
// Kernel 4: diffusion
// =======================================================================
namespace kernel_diffusion
{
constexpr int BlockM = 32;
constexpr int BlockN = 32;
constexpr int num_thread = BlockM * BlockN;
constexpr int load_epoch = ((BlockM + 2) * (BlockN + 2)  + num_thread - 1) / num_thread;

__global__ void cuda_diffusion(double* __restrict__ grid, double* __restrict__ output, int M, int N, double dt)
{
    int flatten_id = threadIdx.x + threadIdx.y * blockDim.x;
    int startx = blockIdx.x * BlockN;
    int starty = blockIdx.y * BlockM;
    int leftlimit = (startx - 1);
    int uplimit = (starty - 1);

    __shared__ double sg[BlockM + 2][BlockN + 2 + 1];

    #pragma unroll
    for(int i = 0; i < load_epoch; i++)
    {
        int row = (flatten_id + i * num_thread) / (BlockN + 2);
        int col = (flatten_id + i * num_thread) % (BlockN + 2);
        int global_row = (uplimit + row);
        int global_col = (leftlimit + col);

        if(row < BlockM + 2)
        {
            //branching is cheaper than modulo
            while (global_row < 0) global_row += M;
            while (global_row >= M) global_row -= M;
            while (global_col < 0) global_col += N;
            while (global_col >= N) global_col -= N;

            sg[row][col] = grid[global_row * N + global_col];
        }
    }

    __syncthreads();

    if(threadIdx.x + startx < N && threadIdx.y + starty < M)
    {
        double curr = sg[threadIdx.y + 1][threadIdx.x + 1];
        double delta = sg[threadIdx.y + 1][threadIdx.x] + sg[threadIdx.y + 1][threadIdx.x + 2] + 
        sg[threadIdx.y][threadIdx.x + 1] + sg[threadIdx.y + 2][threadIdx.x + 1] - 4 * curr;

        output[(threadIdx.x + startx) + (threadIdx.y + starty) * N] = curr + dt * (0.2 * delta - 0.1 * tanh(curr) + 0.05 * sin(curr));
    }
}

template <int T_STEPS>
__global__ void cuda_diffusion_tsteps(double* __restrict__ grid, double* __restrict__ output, int M, int N, double dt)
{
    constexpr int Halo = T_STEPS;
    constexpr int TotalM = BlockM + 2 * Halo;
    constexpr int TotalN = BlockN + 2 * Halo;
    constexpr int SmemWidth = TotalN + 1; 

    __shared__ double smem_buf[2][TotalM * SmemWidth];

    int flatten_id = threadIdx.x + threadIdx.y * blockDim.x;
    int startx = blockIdx.x * BlockN;
    int starty = blockIdx.y * BlockM;

    // 1. 加载初始数据
    int total_elements = TotalM * TotalN;
    for (int i = flatten_id; i < total_elements; i += num_thread) {
        int row = i / TotalN;
        int col = i % TotalN;
        int global_row = starty - Halo + row;
        int global_col = startx - Halo + col;

        while (global_row < 0) global_row += M;
        while (global_row >= M) global_row -= M;
        while (global_col < 0) global_col += N;
        while (global_col >= N) global_col -= N;

        smem_buf[0][row * SmemWidth + col] = grid[global_row * N + global_col];
    }
    __syncthreads();

    int read_idx = 0;
    int write_idx = 1;

    // 2. 多步计算 (修复越界 Bug)
    for (int s = 0; s < T_STEPS; s++) {
        // 关键修复：第 s 步计算的区域，起始坐标必须向内缩 (s+1)，大小必须缩小 2*(s+1)
        // 这样访问 (global_c - 1) 时，最小索引是 (s+1) - 1 = s >= 0，永远不会越界！
        int cur_m = TotalM - 2 * (s + 1);
        int cur_n = TotalN - 2 * (s + 1);
        int offset_r = s + 1;
        int offset_c = s + 1;
        
        int cur_elements = cur_m * cur_n;
        
        for (int i = flatten_id; i < cur_elements; i += num_thread) {
            int local_r = i / cur_n;
            int local_c = i % cur_n;
            int global_r = offset_r + local_r;
            int global_c = offset_c + local_c;
            
            int idx = global_r * SmemWidth + global_c;
            
            double curr = smem_buf[read_idx][idx];
            double left  = smem_buf[read_idx][global_r * SmemWidth + (global_c - 1)];
            double right = smem_buf[read_idx][global_r * SmemWidth + (global_c + 1)];
            double up    = smem_buf[read_idx][(global_r - 1) * SmemWidth + global_c];
            double down  = smem_buf[read_idx][(global_r + 1) * SmemWidth + global_c];
            
            double delta = left + right + up + down - 4.0 * curr;
            
            smem_buf[write_idx][idx] = curr + dt * (0.2 * delta - 0.1 * tanh(curr) + 0.05 * sin(curr));
        }
        
        __syncthreads();
        
        read_idx = 1 - read_idx;
        write_idx = 1 - write_idx;
    }

    // 3. 写回结果
    if (threadIdx.x < BlockN && threadIdx.y < BlockM) {
        int smem_r = Halo + threadIdx.y;
        int smem_c = Halo + threadIdx.x;
        int idx = smem_r * SmemWidth + smem_c;
        
        int global_r = starty + threadIdx.y;
        int global_c = startx + threadIdx.x;
        
        output[global_r * N + global_c] = smem_buf[read_idx][idx];
    }
}

};

// =======================================================================
// Host Function
// =======================================================================
extern "C" void run(
    const double* h_P, const double* h_M, const long long* h_index, const double* h_grid, 
    double* h_energy, double* h_output,
    int N, int D, int gridM, int gridN, double dt, int steps)
{
    static cudaStream_t stream1 = nullptr;
    static cudaStream_t stream2 = nullptr;
    static cudaStream_t stream3 = nullptr;

    static cudaEvent_t event_h2d_m_q = nullptr;
    static cudaEvent_t event_h2d_index = nullptr;
    static cudaEvent_t event_grid_ready = nullptr;
    static cudaEvent_t event_fa_done = nullptr;
    static cudaEvent_t event_index_add_done = nullptr;
    static cudaEvent_t event_output_done = nullptr;

    static double *d_P = nullptr, *d_M = nullptr, *d_Q = nullptr, *d_energy = nullptr, *d_grid = nullptr, *d_output = nullptr;
    static long long *d_index = nullptr;

    if (stream1 == nullptr) {
        cudaStreamCreate(&stream1);
        cudaStreamCreate(&stream2);
        cudaStreamCreate(&stream3);

        cudaEventCreate(&event_h2d_m_q);
        cudaEventCreate(&event_h2d_index);
        cudaEventCreate(&event_grid_ready);
        cudaEventCreate(&event_fa_done);
        cudaEventCreate(&event_index_add_done);
        cudaEventCreate(&event_output_done);
    }

    static int cached_N = 0, cached_D = 0, cached_H = 0, cached_W = 0;
    if (N != cached_N || D != cached_D || gridM != cached_H || gridN != cached_W) {
        if (d_P != nullptr) {
            cudaFree(d_P); cudaFree(d_M); cudaFree(d_Q);
            cudaFree(d_energy); cudaFree(d_grid); cudaFree(d_output); cudaFree(d_index);
        }

        d_P = nullptr; d_M = nullptr; d_Q = nullptr;
        d_energy = nullptr; d_grid = nullptr; d_output = nullptr; d_index = nullptr;
        
        cudaMalloc(&d_P, N * D * sizeof(double));
        cudaMalloc(&d_M, D * D * sizeof(double));
        cudaMalloc(&d_Q, N * D * sizeof(double));
        cudaMalloc(&d_energy, N * sizeof(double));
        cudaMalloc(&d_grid, gridM * gridN * sizeof(double));
        cudaMalloc(&d_output, gridM * gridN * sizeof(double));
        cudaMalloc(&d_index, N * 2 * sizeof(long long));

        cached_N = N; cached_D = D; cached_H = gridM; cached_W = gridN;
    }

    //------------------------------------------------------------------------------------
    //cudaMallocAsync(&d_M, D * D * sizeof(double),stream2);
    //cudaMallocAsync(&d_Q, N * D * sizeof(double),stream2);
    cudaMemcpyAsync(d_M, h_M, D * D * sizeof(double), cudaMemcpyHostToDevice, stream2);
    //cudaMallocAsync(&d_energy, N * sizeof(double),stream3);
    cudaEventRecord(event_h2d_m_q,stream2);

    //cudaMallocAsync(&d_P, N * D * sizeof(double),stream1);
    cudaMemcpyAsync(d_P, h_P, N * D * sizeof(double), cudaMemcpyHostToDevice, stream1);
    cudaStreamWaitEvent(stream1,event_h2d_m_q);

    //cudaMallocAsync(&d_grid, gridM * gridN * sizeof(double),stream3);
    //cudaMallocAsync(&d_output, gridM * gridN * sizeof(double),stream3);
    cudaMemcpyAsync(d_grid, h_grid, gridM * gridN * sizeof(double), cudaMemcpyHostToDevice, stream3);
    cudaEventRecord(event_grid_ready,stream3);

    //------------------------------------------------------------------------------------
    //cudaMallocAsync(&d_index, N * 2 * sizeof(long long),stream2);
    cudaMemcpyAsync(d_index, h_index, N * 2 * sizeof(long long), cudaMemcpyHostToDevice, stream2);
    cudaEventRecord(event_h2d_index,stream2);

    dim3 block_mm(kernel_matmul::BlockN / kernel_matmul::ThreadN, kernel_matmul::BlockM / kernel_matmul::ThreadM);
    dim3 grid_mm((D + kernel_matmul::BlockN - 1) / kernel_matmul::BlockN, (N + kernel_matmul::BlockM - 1) / kernel_matmul::BlockM);
    kernel_matmul::cuda_matmul<<<grid_mm, block_mm, 0, stream1>>>(d_P, d_M, d_Q, N, D, D);  

    double scale = 1.0 / sqrt((double)D);
    dim3 block_fa(kernel_fa::WARPS * 32); // 8 warps * 32 lanes
    dim3 grid_fa((N + kernel_fa::WARPS - 1) / kernel_fa::WARPS);
    kernel_fa::flash_attention_energy<<<grid_fa, block_fa, 0, stream1>>>(d_Q, d_P, d_energy, N, D, scale);
    cudaEventRecord(event_fa_done,stream1);
    cudaStreamWaitEvent(stream1,event_h2d_index);
    
    cudaStreamWaitEvent(stream3, event_fa_done);
    //cudaFreeAsync(d_P,stream3);
    //cudaFreeAsync(d_M,stream3);
    //cudaFreeAsync(d_Q,stream3);

    //------------------------------------------------------------------------------------
    cudaStreamWaitEvent(stream1, event_grid_ready, 0);
    int bm = kernel_index_add::BlockM;
    kernel_index_add::cuda_index_add<<<(N + bm - 1) / bm, bm, 0, stream1>>>(d_index, d_energy, d_grid, N, gridM, gridN);
    cudaEventRecord(event_index_add_done,stream1);
    
    // double* temp;
    // double* d_in = d_grid;      
    // double* d_out = d_output;   
    // for(int i = 0; i < steps; i++) {
    //     dim3 block_diff(kernel_diffusion::BlockN, kernel_diffusion::BlockM);
    //     dim3 grid_diff((gridN + kernel_diffusion::BlockN - 1) / kernel_diffusion::BlockN, 
    //                     (gridM + kernel_diffusion::BlockM - 1) / kernel_diffusion::BlockM);
    //     kernel_diffusion::cuda_diffusion<<<grid_diff, block_diff, 0, stream1>>>(d_in, d_out, gridM, gridN, dt);
        
    //     temp = d_in; 
    //     d_in = d_out; 
    //     d_out = temp;
    // }

    double* temp;
    double* d_in = d_grid;      
    double* d_out = d_output;   
    if(steps < 8)
    {
        for(int i = 0; i < steps; i++)
        {
            dim3 block_diff(kernel_diffusion::BlockN, kernel_diffusion::BlockM);
            dim3 grid_diff((gridN + kernel_diffusion::BlockN - 1) / kernel_diffusion::BlockN, 
                            (gridM + kernel_diffusion::BlockM - 1) / kernel_diffusion::BlockM);
            kernel_diffusion::cuda_diffusion<<<grid_diff, block_diff, 0, stream1>>>(d_in, d_out, gridM, gridN, dt);

            temp = d_in;
            d_in = d_out;
            d_out = temp;
        }
    }
    else
    {
        int _epoch_4 = steps / 4;
        int _epoch_2 = (steps % 4) / 2;
        int _epoch_1 = steps % 2;

        dim3 block_diff(kernel_diffusion::BlockN, kernel_diffusion::BlockM);
        dim3 grid_diff((gridN + kernel_diffusion::BlockN - 1) / kernel_diffusion::BlockN, 
                        (gridM + kernel_diffusion::BlockM - 1) / kernel_diffusion::BlockM);
        for(int i = 0; i < _epoch_4; i++)
        {
            kernel_diffusion::cuda_diffusion_tsteps<4><<<grid_diff, block_diff, 0, stream1>>>(d_in, d_out, gridM, gridN, dt);

            temp = d_in;
            d_in = d_out;
            d_out = temp;
        }
        for(int i = 0; i < _epoch_2; i++)
        {
            kernel_diffusion::cuda_diffusion_tsteps<2><<<grid_diff, block_diff, 0, stream1>>>(d_in, d_out, gridM, gridN, dt);

            temp = d_in;
            d_in = d_out;
            d_out = temp;
        }
        for(int i = 0; i < _epoch_1; i++)
        {
            kernel_diffusion::cuda_diffusion<<<grid_diff, block_diff, 0, stream1>>>(d_in, d_out, gridM, gridN, dt);

            temp = d_in;
            d_in = d_out;
            d_out = temp;
        }
    }
    cudaMemcpyAsync(h_output, d_in, gridM * gridN * sizeof(double), cudaMemcpyDeviceToHost, stream1);
    //cudaFreeAsync(d_output,stream1);

    cudaStreamWaitEvent(stream2,event_index_add_done);
    cudaMemcpyAsync(h_energy, d_energy, N * sizeof(double), cudaMemcpyDeviceToHost,stream2);
    //cudaFreeAsync(d_energy,stream2);
    //cudaFreeAsync(d_index,stream2);

    cudaStreamWaitEvent(stream3,event_output_done);
    //cudaFreeAsync(d_grid,stream3);

    //------------------------------------------------------------------------------------
    
    cudaDeviceSynchronize();

    // cudaStreamDestroy(stream1);
    // cudaStreamDestroy(stream2);
    // cudaStreamDestroy(stream3);
    // cudaEventDestroy(event_grid_ready);
    // cudaEventDestroy(event_h2d_index);
    // cudaEventDestroy(event_h2d_m_q);
    // cudaEventDestroy(event_fa_done);
    // cudaEventDestroy(event_index_add_done);
    // cudaEventDestroy(event_output_done);
}

extern "C" void test_matmul(
    const double* h_P, const double* h_M, double* h_Q,
    int N, int D)
{
    // 1. 分配显存
    double *d_P, *d_M, *d_Q;
    cudaMalloc(&d_P, N * D * sizeof(double));
    cudaMalloc(&d_M, D * D * sizeof(double));
    cudaMalloc(&d_Q, N * D * sizeof(double));

    // 2. 拷贝数据到 GPU
    cudaMemcpy(d_P, h_P, N * D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_M, h_M, D * D * sizeof(double), cudaMemcpyHostToDevice);

    // 3. Kernel 1: Q = P @ M
    dim3 block_mm(16, 16);
    dim3 grid_mm((D + kernel_matmul::BlockN - 1) / kernel_matmul::BlockN, (N + kernel_matmul::BlockM - 1) / kernel_matmul::BlockM);
    kernel_matmul::cuda_matmul<<<grid_mm, block_mm>>>(d_P, d_M, d_Q, N, D, D);

    // 5. 拷贝结果回 CPU
    cudaDeviceSynchronize();
    cudaMemcpy(h_Q, d_Q, N * D * sizeof(double), cudaMemcpyDeviceToHost);

    // 6. 释放显存
    cudaFree(d_P);
    cudaFree(d_M);
    cudaFree(d_Q);
}

extern "C" void test_fa(
    const double* h_Q, const double* h_P, double* h_energy,
    int N, int D)
{
    double *d_Q, *d_P, *d_energy;
    cudaMalloc(&d_Q, N * D * sizeof(double));
    cudaMalloc(&d_P, N * D * sizeof(double));
    cudaMalloc(&d_energy, N * sizeof(double));

    cudaMemcpy(d_Q, h_Q, N * D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_P, h_P, N * D * sizeof(double), cudaMemcpyHostToDevice);

    double scale = 1.0 / sqrt((double)D);
    dim3 block_fa(kernel_fa::WARPS * 32);
    dim3 grid_fa((N + kernel_fa::WARPS - 1) / kernel_fa::WARPS);
    kernel_fa::flash_attention_energy<<<grid_fa, block_fa>>>(d_Q, d_P, d_energy, N, D, scale);

    cudaDeviceSynchronize();
    cudaMemcpy(h_energy, d_energy, N * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_P);
    cudaFree(d_energy);
}

extern "C" void* alloc_pinned(size_t bytes) {
    cudaFree(0); 
    void* ptr = nullptr;
    cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
    return ptr;
}

extern "C" void free_pinned(void* ptr) {
    cudaFreeHost(ptr);
}