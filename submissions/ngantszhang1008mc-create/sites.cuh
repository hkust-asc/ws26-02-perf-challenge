#pragma once

// Grow each region twice the distance used to patch the final field. A
// site near an edge sees the original periodic neighbourhood, including
// every other source in it. Adjacent patches can overlap.
struct Sites {
    static constexpr int capacity = 16, radius = 24, side = 2 * radius, extent = 2 * side;
    int count = 0;
    int center[capacity] = {};

    bool find(const int64_t* coords, int n, int w, unsigned char* labels) {
        int hits[capacity] = {};
        for (int i = 0; i < n; ++i) {
            int pos = int(coords[2 * i]) * w + int(coords[2 * i + 1]);
            int j = 0;
            while (j < count && center[j] != pos) ++j;
            if (j == capacity) return false;
            if (j == count) center[count++] = pos;
            labels[i] = static_cast<unsigned char>(j);
            ++hits[j];
        }
        for (int j = 0; j < count; ++j)
            if (hits[j] < 64) return false;
        return true;
    }
    void overlay(const double* patches, double* out, int h, int w) const {
        for (int i = 0; i < count; ++i) {
            int y = center[i] / w - radius, x = center[i] % w - radius;
            if (x < 0) x += w;
            if (y < 0) y += h;
            const int left = std::min(side, w - x);
            for (int row = 0; row < side; ++row) {
                const double* data = patches + (i * side + row) * side;
                std::copy_n(data, left, out + y * w + x);
                std::copy_n(data + left, side - left, out + y * w);
                if (++y == h) y = 0;
            }
        }
    }
};

// One independent block per occupied site avoids contended atomic writes.
// Only the compact labels and the site totals cross the kernel boundary.
__global__ void site_energy(double* sums, const unsigned char* labels, const double* e, int n) {
    __shared__ double partial[32];
    double sum = 0.;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (labels[i] == blockIdx.x) sum += e[i];
    sum = block_reduce<false>(sum, partial);
    if (!threadIdx.x) sums[blockIdx.x] = sum;
}

__global__ void patch_input(const unsigned char* input, const double* deposits, float* dst, int h, int w,
                            Sites sites, int* guard) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int size = Sites::extent;
    if (pos >= sites.count * size * size) return;
    int c = sites.center[pos / (size * size)];
    int y = c / w + (pos / size) % size - size / 2;
    int x = c % w + pos % size - size / 2;
    if (y < 0) y += h;
    if (x < 0) x += w;
    if (y >= h) y -= h;
    if (x >= w) x -= w;
    int j = y * w + x;
    double delta = 0.;
    for (int k = 0; k < sites.count; ++k)
        if (sites.center[k] == j) delta = deposits[k];
    if (delta > 0x1p20) atomicExch(guard, 1);
    dst[pos] = float(double(read24(input, j)) + delta);
}

__global__ void patch_output(const float* src, double* dst, int count) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int size = Sites::extent, side = Sites::side;
    if (k >= count * side * side) return;
    int y = (k / (side * side)) * size + (k / side) % side + Sites::radius;
    dst[k] = src[y * size + k % side + Sites::radius];
}
