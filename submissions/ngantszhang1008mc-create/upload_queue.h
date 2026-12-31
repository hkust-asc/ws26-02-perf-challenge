#pragma once

using Transfer = void (*)(void*, int, int, int);
bool queue_grid(const double*, unsigned char*, int, int, void*, Transfer);
namespace host {
constexpr int slots = 6;
}

#ifndef __CUDACC__
#include <algorithm>
#include <atomic>
#include <exception>
#include <thread>
#include "packing.h"

namespace host {
struct alignas(64) SlotStatus {
    std::atomic<int> status{0};
};

// The calling thread owns all CUDA operations. Each producer writes whole,
// disjoint chunks. A slot is available only after its prior DMA has completed.
template <int Bytes, class Acquire, class Send>
bool upload_queue(const double* src, unsigned char* buffer, int count, int chunk, int threads,
                  Acquire acquire, Send send) {
    int pieces = (count + chunk - 1) / chunk;
    SlotStatus ready[slots];
    std::atomic<int> granted{0};
    bool ok = true;
    std::exception_ptr failure;
#pragma omp parallel num_threads(threads) if (pieces > 3)
    {
        int worker = 0, team = 1;
#ifdef _OPENMP
        worker = omp_get_thread_num();
        team = omp_get_num_threads();
#endif
        auto encode = [&](int piece) {
            int i = chunk * piece;
            return pack<Bytes>(src + i, buffer + Bytes * chunk * (piece % slots),
                               std::min(chunk, count - i), 1);
        };
        if (worker == 0) {
            try {
                if (team == 1) {
                    for (int j = 0; j < pieces; ++j) {
                        int slot = j % slots;
                        acquire(slot);
                        if (!encode(j)) {
                            ok = false;
                            break;
                        }
                        send(slot, j * chunk, std::min(chunk, count - j * chunk));
                    }
                } else {
                    int released = 0;
                    for (int j = 0; j < pieces; ++j) {
                        int target = std::min(pieces, j + std::min(slots, team));
                        while (released < target) {
                            acquire(released % slots);
                            granted.store(++released, std::memory_order_release);
                        }
                        int slot = j % slots;
                        int value = 0;
                        for (unsigned spin = 0; !value; ++spin) {
                            value = ready[slot].status.load(std::memory_order_acquire);
                            if ((spin & 1023) == 1023) std::this_thread::yield();
                        }
                        if (value < 0) {
                            ok = false;
                            break;
                        }
                        ready[slot].status.store(0, std::memory_order_relaxed);
                        send(slot, j * chunk, std::min(chunk, count - j * chunk));
                    }
                }
            } catch (...) {
                failure = std::current_exception();
            }
            granted.store(-1, std::memory_order_release);
        } else {
            for (int j = worker - 1; j < pieces; j += team - 1) {
                int lim;
                unsigned spin = 0;
                while ((lim = granted.load(std::memory_order_acquire)) >= 0 && lim <= j)
                    if ((++spin & 1023) == 0) std::this_thread::yield();
                if (lim < 0) break;
                ready[j % slots].status.store(encode(j) ? 1 : -1, std::memory_order_release);
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
    return ok;
}
} // namespace host
#endif
