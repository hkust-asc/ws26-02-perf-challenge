// Error handling, device memory and small helpers shared by all stages.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>

// Leaves the enclosing function on the first CUDA, cuBLAS or cuFFT error.
#define CHECK(call)                                                             \
    do {                                                                        \
        if (const int check_status = static_cast<int>(call)) {                  \
            fprintf(stderr, "%s:%d: error %d\n", __FILE__, __LINE__, check_status); \
            return check_status;                                                \
        }                                                                       \
    } while (0)

constexpr int kBlockSize = 256;   // threads per block in all one-dimensional kernels

inline int blocks_for(size_t items) {
    return static_cast<int>((items + kBlockSize - 1) / kBlockSize);
}

// Device memory that only grows. It is reused between calls, but its contents are not,
// and it is released when the process ends.
template <class T>
struct DeviceBuffer {
    T *data = nullptr;
    size_t capacity = 0;

    int reserve(size_t count) {
        if (count <= capacity) return 0;
        CHECK(cudaFree(data));
        data = nullptr;
        capacity = 0;
        CHECK(cudaMalloc(&data, count * sizeof(T)));
        capacity = count;
        return 0;
    }
};

// Work submitted to `later` after this call waits for everything already submitted to `earlier`.
inline int order_streams(cudaStream_t earlier, cudaStream_t later, cudaEvent_t event) {
    CHECK(cudaEventRecord(event, earlier));
    CHECK(cudaStreamWaitEvent(later, event, 0));
    return 0;
}

template <class From, class To>
__global__ void cast_array(const From *from, To *to, size_t count) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) to[i] = static_cast<To>(from[i]);
}

// Periodic boundary: maps an index outside [0, n) back into the grid.
__device__ __forceinline__ int wrap_index(int i, int n) {
    while (i < 0) i += n;
    while (i >= n) i -= n;
    return i;
}
