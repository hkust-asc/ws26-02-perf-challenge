// Host-device transfers through page-locked memory.
#pragma once

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#include "common.cuh"

constexpr size_t kChunk = size_t{1} << 17;   // elements per download chunk

// Page-locked host memory that is reserved once per call and handed out piece by piece.
class PinnedArena {
public:
    template <class T>
    static size_t bytes_for(size_t count) { return (count * sizeof(T) + 63) / 64 * 64; }

    int reserve(size_t bytes) {
        used_ = 0;
        if (bytes <= capacity_) return 0;
        CHECK(cudaFreeHost(data_));
        data_ = nullptr;
        capacity_ = 0;
        CHECK(cudaMallocHost(reinterpret_cast<void **>(&data_), bytes));
        capacity_ = bytes;
        return 0;
    }

    template <class T>
    T *allocate(size_t count) {
        T *piece = reinterpret_cast<T *>(data_ + used_);
        used_ += bytes_for<T>(count);
        return piece;
    }

    void rewind() { used_ = 0; }

private:
    char *data_ = nullptr;
    size_t capacity_ = 0, used_ = 0;
};

// Uploads through a ring of small staging buffers. They fit into the CPU cache, so the converted
// data does not make another round trip through main memory.
class StagingRing {
public:
    int initialize() {
        CHECK(cudaMallocHost(reinterpret_cast<void **>(&data_), kSlotBytes * kSlots));
        for (cudaEvent_t &event : slot_free_) CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        return 0;
    }

    // Copies and converts `count` values. `max_abs` is raised to the largest magnitude seen.
    template <class From, class To>
    int upload(const From *from, To *to, size_t count, cudaStream_t stream, double *max_abs = nullptr) {
        const size_t slot_values = kSlotBytes / sizeof(To);
        for (size_t begin = 0; begin < count; begin += slot_values, slot_ = (slot_ + 1) % kSlots) {
            const size_t length = std::min(slot_values, count - begin);
            CHECK(cudaEventSynchronize(slot_free_[slot_]));
            To *staging = reinterpret_cast<To *>(data_ + slot_ * kSlotBytes);
            const From *source = from + begin;
            double largest = 0;
#pragma omp simd reduction(max : largest)
            for (size_t i = 0; i < length; i++) {
                const double magnitude = std::fabs(static_cast<double>(source[i]));
                largest = magnitude > largest ? magnitude : largest;
                staging[i] = static_cast<To>(source[i]);
            }
            if (max_abs) *max_abs = std::max(*max_abs, largest);
            CHECK(cudaMemcpyAsync(to + begin, staging, length * sizeof(To), cudaMemcpyHostToDevice, stream));
            CHECK(cudaEventRecord(slot_free_[slot_], stream));
        }
        return 0;
    }

private:
    static constexpr size_t kSlotBytes = 256 << 10;
    static constexpr int kSlots = 6;
    char *data_ = nullptr;
    cudaEvent_t slot_free_[kSlots];
    int slot_ = 0;
};

// Converts on up to four CPU cores.
template <class From, class To>
void cast_on_host(const From *from, To *to, size_t count) {
    static const int threads = std::min(4, omp_get_num_procs());
    const long n = static_cast<long>(count);
#pragma omp parallel for simd num_threads(threads) if (n > 8192)
    for (long i = 0; i < n; i++) to[i] = static_cast<To>(from[i]);
}

// Downloads in chunks and converts each chunk as soon as it has arrived.
template <class From, class To>
int download(const From *from, To *to, size_t count, PinnedArena &arena, cudaStream_t stream) {
    static std::vector<cudaEvent_t> arrived;
    From *staging = arena.allocate<From>(count);
    for (size_t begin = 0, k = 0; begin < count; begin += kChunk, k++) {
        if (k == arrived.size()) {
            cudaEvent_t event;
            CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            arrived.push_back(event);
        }
        const size_t bytes = std::min(kChunk, count - begin) * sizeof(From);
        CHECK(cudaMemcpyAsync(staging + begin, from + begin, bytes, cudaMemcpyDeviceToHost, stream));
        CHECK(cudaEventRecord(arrived[k], stream));
    }
    for (size_t begin = 0, k = 0; begin < count; begin += kChunk, k++) {
        CHECK(cudaEventSynchronize(arrived[k]));
        cast_on_host(staging + begin, to + begin, std::min(kChunk, count - begin));
    }
    return 0;
}

// Device-to-host bandwidth in bytes per second, measured once (the cluster has x4 and x16 links).
// Returns 0 if the measurement fails, which selects the path for slow links.
inline double download_bandwidth() {
    static double bandwidth = 0;
    if (bandwidth > 0) return bandwidth;
    const size_t bytes = 8 << 20;
    void *host = nullptr, *device = nullptr;
    if (cudaMallocHost(&host, bytes) == cudaSuccess && cudaMalloc(&device, bytes) == cudaSuccess) {
        for (int trial = 0; trial < 3; trial++) {
            const auto start = std::chrono::steady_clock::now();
            if (cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) break;
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
            bandwidth = std::max(bandwidth, bytes / elapsed.count());
        }
    }
    cudaFreeHost(host);
    cudaFree(device);
    return bandwidth;
}
