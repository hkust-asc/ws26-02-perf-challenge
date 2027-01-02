// Stage 2: adds the particle energies to the grid.
#pragma once

#include <cmath>
#include <cstdint>

#include "common.cuh"

// atomicAdd makes particles that share a cell accumulate.
__global__ void deposit_energies(double *grid, const int64_t *coords, const double *energy, int N, int W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) atomicAdd(&grid[coords[2 * i] * W + coords[2 * i + 1]], energy[i]);
}

// Largest magnitude among the cells that received energy. It is stored as the bits of a float:
// for non-negative floats the integer order is the same.
__global__ void find_max_deposit(const double *grid, const int64_t *coords, int N, int W, int *max_bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double value = grid[coords[2 * i] * W + coords[2 * i + 1]];
    atomicMax(max_bits, __float_as_int(static_cast<float>(fabs(value))));
}

// Builds one strip (with its ghost rows) from the initial grid and the separately stored deposits.
__global__ void assemble_strip(const float *grid, const double *deposits, float *strip, int H, int W,
                               int first_row, size_t cells) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= cells) return;
    const int row = wrap_index(first_row + static_cast<int>(i / W), H);
    const size_t source = static_cast<size_t>(row) * W + i % W;
    strip[i] = static_cast<float>(grid[source] + deposits[source]);
}
