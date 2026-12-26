#pragma once

template <class T> struct Pinned {
    T* data = nullptr;
    size_t capacity = 0;
    ~Pinned() {
        if (data) cudaFreeHost(data);
    }

    T* reserve(size_t n) {
        if (n > capacity) {
            if (data) check(cudaFreeHost(data));
            data = nullptr;
            capacity = 0;
            check(cudaMallocHost(&data, n * sizeof(T)));
            capacity = n;
        }
        return data;
    }
};

// A graph describes a sequence of kernel launches. The input arrays are
// refilled before each replay. Every pointer and scalar used by a launch
// is part of the match, including the per-strip rejection flag.
struct SweepGraph {
#ifdef __CUDACC__
    cudaGraphExec_t exec = nullptr;
    int height = 0, width = 0, count = 0;
    float delta = 0.f;
    float *first = nullptr, *second = nullptr;
    int* safety = nullptr;
    bool background = false, ends_first = false;
    ~SweepGraph() {
        if (exec) cudaGraphExecDestroy(exec);
    }
#endif

    float* run(float* src, float* dst, int h, int w, int steps, float dt, cudaStream_t stream, int* reject,
               bool quiet) {
#ifdef __CUDACC__
        if (steps >= 32) {
            if (!exec || height != h || width != w || count != steps || delta != dt || src != first ||
                dst != second || reject != safety || quiet != background) {
                if (exec) {
                    check(cudaGraphExecDestroy(exec));
                    exec = nullptr;
                }
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                float* result = update_grid(src, dst, h, w, steps, dt, stream, reject, quiet);
                cudaGraph_t graph;
                check(cudaStreamEndCapture(stream, &graph));
                auto status = cudaGraphInstantiateWithFlags(&exec, graph, 0);
                cudaGraphDestroy(graph);
                check(status);
                height = h;
                width = w;
                count = steps;
                delta = dt;
                first = src;
                second = dst;
                safety = reject;
                background = quiet;
                ends_first = result == src;
            }
            check(cudaGraphLaunch(exec, stream));
            return ends_first ? src : dst;
        }
#endif
        return update_grid(src, dst, h, w, steps, dt, stream, reject, quiet);
    }
};

struct Pipeline {
    SweepGraph sweeps[2][8], patch_work;
    cudaStream_t down, background;
    Buffer<float> patch, patch_next;
    Buffer<double> interiors;
    Pinned<double> patch_host;
    cudaEvent_t ready, done, reusable[host::slots], delivered[8], begin_copy, end_copy;
    Pinned<unsigned char> received;
    bool tested = false, compact_output = false;
    Pinned<unsigned char> input, labels;
    Pinned<double> energy;
    Pinned<int> status;
    Buffer<unsigned char> packed;
    Buffer<float> grid, alternate;
    Buffer<int> packed_p, sorted, order, guard;
    Buffer<uint4> keys, queries;
    Buffer<float2> offsets;
    Buffer<float> moment, num;
    Buffer<double> gram;
    Buffer<float2> stats;
    Buffer<unsigned> masks;
    Pinned<unsigned char> stage;

    int sms = 0;
    Pipeline() {
        int device = 0;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        for (auto& e : delivered) check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        check(cudaEventCreate(&begin_copy));
        check(cudaEventCreate(&end_copy));
        for (auto& e : reusable) check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        check(cudaStreamCreateWithFlags(&background, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&down, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }
    ~Pipeline() {
        for (auto e : delivered) cudaEventDestroy(e);
        cudaEventDestroy(begin_copy);
        cudaEventDestroy(end_copy);
        for (auto e : reusable) cudaEventDestroy(e);
        cudaEventDestroy(ready);
        cudaEventDestroy(done);
        cudaStreamDestroy(down);
        cudaStreamDestroy(background);
    }
    void uploaded(cudaStream_t in, cudaStream_t stream) {
        check(cudaEventRecord(ready, in));
        check(cudaStreamWaitEvent(stream, ready, 0));
    }
    void download(void* dst, const void* src, size_t bytes, cudaStream_t stream, bool measure = false) {
        check(cudaEventRecord(done, stream));
        check(cudaStreamWaitEvent(down, done, 0));
        if (measure) check(cudaEventRecord(begin_copy, down));
        check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, down));
        if (measure) check(cudaEventRecord(end_copy, down));
    }
};

#include "tensor.cuh"

void dense_energy(Workspace& ws, const double* p, const double* m, int n, int d, double* e) {
    auto stream = ws.stream;
    auto blas = ws.blas;
    auto nd = size_t(n) * d;
    auto dd = size_t(d) * d;
    double* P = ws.p.reserve(nd);
    double* Q = ws.q.reserve(nd);
    double* M = ws.m.reserve(dd);
    double* U = ws.u.reserve(nd);
    double* S = ws.scores.reserve(size_t(n) * n);
    check(cudaMemcpyAsync(P, p, nd * sizeof(double), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(M, m, dd * sizeof(double), cudaMemcpyHostToDevice, stream));
    const double scale = 1. / std::sqrt(double(d)), zero = 0, one = 1;
    check(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, d, n, d, &one, M, d, P, d, &zero, Q, d));
    check(cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, d, &scale, P, d, Q, d, &zero, S, n));
    normalize_rows(S, n, n, stream);
    check(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, d, n, n, &one, P, d, S, n, &zero, U, d));
    energy_norm<<<(n + 7) / 8, 256, 0, stream>>>(U, e, n, d);
    check(cudaGetLastError());
}

bool pipeline(Workspace& ws, const double* p, const double* m, const double* g, const int64_t* coords,
              int n, int d, int h, int w, int steps, double dt, double* out, double* energy) {
    if (h < 128 || w < 128 || size_t(h) * w < 65536 || size_t(h) * w > (1u << 25) || steps < 1 ||
        steps > 192 || dt <= 0 || dt > .125 || dt * steps > 11.5 || n > 32768 || d > 256)
        return false;
    const bool tensor = n >= 2048 && d > 32 && d <= 128;
    // Retain full precision for short, modest-size fields when the energy
    // path already uses doubles. Keep the dense score buffer below 1 GiB.
    if (!tensor && (size_t(h) * w * steps <= (1u << 23) || size_t(n) * n > (1u << 27))) return false;
    const double norm = tensor ? 4.0 * d : Accuracy::max_norm(p, n, d);
    if (norm > 8. * d) return false;
    const Accuracy accuracy(norm, m, n, d);
    if (accuracy.start_ordered()) return false;
    static thread_local Pipeline pipe;
    const int cells = h * w;
    Sites sites;
    const bool concentrated = tensor && sites.find(coords, n, w, pipe.labels.reserve(n));
    const bool local = concentrated && cells >= 512 * 1024 && steps >= 28 && dt * steps <= 10.6;
    int bands = std::min({8, h / 96, std::max(1, cells / (512 * 1024))});
    if (local) bands = std::min(5, h / 96);
    // Each vertical step has weight 0.2*dt. The tail of the resulting
    // random walk decays rapidly outside the band. A background strip
    // has no deposits, hence its initial field is bounded by the codec.
    const int radius = steps * dt <= 8.25 ? (local ? 16 : 20) : (local ? 20 : 24);
    const int halo = bands > 1 ? std::min(steps, radius) : 0;
    // The first strip writes starting at row halo. This rotation lets
    // the leading strip start work before the end of the grid arrives.
    // The last write wraps around to fill the first halo rows.
    const int band_cells = ((h + bands - 1) / bands + 2 * halo) * w;
    auto attention = ws.stream;
    auto stream = local ? pipe.background : attention;
    auto upload = ws.copy;
    auto ij = ws.coords.reserve(2 * n);
    auto E = ws.energy.reserve(n);
    auto deposits = ws.field.reserve(local ? sites.count : cells);
    auto result = ws.next.reserve(cells);
    const bool compact = pipe.compact_output && cells >= 131072;
    const bool measure = !pipe.tested && cells >= 262144;
    auto received = compact ? pipe.received.reserve(3 * cells) : nullptr;
    auto bytes = reinterpret_cast<unsigned char*>(result);
    constexpr int chunk_size = 65536;
    auto source = pipe.input.reserve(host::slots * 3 * chunk_size);
    auto packed = pipe.packed.reserve(3 * cells);
    auto values = pipe.grid.reserve(band_cells);
    auto alternate = pipe.alternate.reserve(band_cells);
    auto pinned_e = pipe.energy.reserve(n);
    auto guard = pipe.guard.reserve(1 + bands);
    auto flags = pipe.status.reserve(1 + bands);
    check(cudaMemsetAsync(guard, 0, (1 + bands) * sizeof(int), attention));
    if (local) pipe.uploaded(attention, stream);

    // When all sites are concentrated, labels index distinct sites.
    // Otherwise copy the original coordinate pairs, including duplicates.
    const void* positions = local ? static_cast<const void*>(pipe.labels.data) : coords;
    size_t transfer = local ? size_t(n) : 2 * n * sizeof(int64_t);
    check(cudaMemcpyAsync(ij, positions, transfer, cudaMemcpyHostToDevice, attention));
    if (!local) check(cudaMemsetAsync(deposits, 0, cells * sizeof(double), attention));
    int region = sites.count * Sites::extent * Sites::extent;
    int interior = sites.count * Sites::side * Sites::side;
    if (local) {
        pipe.patch.reserve(region);
        pipe.patch_next.reserve(region);
        pipe.patch_host.reserve(interior);
        pipe.interiors.reserve(interior);
    }
    auto issue_energy = [&] {
        if (tensor) {
            if (!tensor_energy(pipe, ws, p, m, n, d, concentrated)) return false;
        } else {
            dense_energy(ws, p, m, n, d, E);
        }
        if (local)
            site_energy<<<sites.count, 256, 0, attention>>>(deposits, reinterpret_cast<unsigned char*>(ij),
                                                            E, n);
        else {
            deposit<<<(n + 255) / 256, 256, 0, attention>>>(deposits, ij, E, n, w);
        }
        return true;
    };
    if (!local && !issue_energy()) return false;
    bool ok = true;
    int copied = 0;
    int expanded = 0;
    auto unpack = [&](int b) {
        int y = int(int64_t(b) * h / bands);
        int rows = int(int64_t(b + 1) * h / bands) - y;
        int begin = (y + halo) * w, count = rows * w;
        int linear = std::min(count, cells - begin);
        expand_output(received + 3 * y * w, out + begin, linear);
        if (linear < count) expand_output(received + 3 * (y * w + linear), out, count - linear);
    };
    auto run_band = [&](int b, bool retry) {
        const int y = int(int64_t(b) * h / bands);
        const int rows = int(int64_t(b + 1) * h / bands) - y;
        const int offset = y * w;
        const int length = (rows + 2 * halo) * w;
        pipe.uploaded(upload, stream);
        start_band<<<(length + 255) / 256, 256, 0, stream>>>(packed, local ? nullptr : deposits, values,
                                                             offset, length, cells);
        float* end = retry ? update_grid(values, alternate, rows + 2 * halo, w, steps, float(dt), stream)
                           : pipe.sweeps[local][b].run(values, alternate, rows + 2 * halo, w, steps,
                                                       float(dt), stream, guard + 1 + b, local);
        const int begin = (y + halo) * w;
        const int count = rows * w;
        if (compact) {
            packed_output<<<(count + 255) / 256, 256, 0, stream>>>(end + halo * w, bytes + offset * 3,
                                                                   count, guard);
            pipe.download(received + offset * 3, bytes + offset * 3, count * 3, stream);
            check(cudaEventRecord(pipe.delivered[b], pipe.down));
        } else {
            finish_band<<<(count + 255) / 256, 256, 0, stream>>>(end + halo * w, result + offset, count);
            const int linear = std::min(count, cells - begin);
            pipe.download(out + begin, result + offset, linear * sizeof(double), stream,
                          measure && !b && !retry);
            if (linear < count)
                check(cudaMemcpyAsync(out, result + offset + linear, (count - linear) * sizeof(double),
                                      cudaMemcpyDeviceToHost, pipe.down));
        }
    };
    int next_band = 0;
    auto needed = [&](int b) { return std::min(cells, (int(int64_t(b + 1) * h / bands) + 2 * halo) * w); };
    // Pack successive strips without a barrier between strips. The
    // caller owns CUDA and can issue a strip as soon as its halo arrives.
    auto upload_to = [&](int limit) {
        const int base = copied;
        auto transfer = [&](int slot, int start, int count) {
            if (!count) {
                check(cudaEventSynchronize(pipe.reusable[slot]));
                return;
            }
            int pos = base + start;
            check(cudaMemcpyAsync(packed + 3 * pos, source + 3 * slot * chunk_size, 3 * count,
                                  cudaMemcpyHostToDevice, upload));
            check(cudaEventRecord(pipe.reusable[slot], upload));
            copied = pos + count;
            while (next_band < bands && copied >= needed(next_band)) {
                run_band(next_band++, false);
                if (compact && expanded + 1 < next_band) {
                    auto state = cudaEventQuery(pipe.delivered[expanded]);
                    if (state == cudaSuccess)
                        unpack(expanded++);
                    else if (state != cudaErrorNotReady)
                        check(state);
                }
            }
        };
        auto callback = [](void* state, int slot, int start, int count) {
            (*static_cast<decltype(transfer)*>(state))(slot, start, count);
        };
        return queue_grid(g + base, source, limit - base, chunk_size, &transfer, callback);
    };
    if (local) ok = upload_to(needed(0)) && issue_energy();
    if (ok && copied < cells) ok = upload_to(cells);
    if (local && ok) {
        pipe.uploaded(upload, attention);
        patch_input<<<(region + 255) / 256, 256, 0, attention>>>(packed, deposits, pipe.patch.ptr, h, w,
                                                                 sites, guard);
        float* field = pipe.patch_work.run(pipe.patch.ptr, pipe.patch_next.ptr, sites.count * Sites::extent,
                                           Sites::extent, steps, float(dt), attention, nullptr, false);
        patch_output<<<(interior + 255) / 256, 256, 0, attention>>>(field, pipe.interiors.ptr, sites.count);
        pipe.download(pipe.patch_host.data, pipe.interiors.ptr, interior * sizeof(double), attention);
    }
    if (ok) pipe.download(pinned_e, E, n * sizeof(double), attention);
    check(cudaGetLastError());
    if (ok)
        check(cudaMemcpyAsync(flags, guard, (1 + bands) * sizeof(int), cudaMemcpyDeviceToHost, pipe.down));
    if (compact && ok) {
        while (expanded < bands) {
            check(cudaEventSynchronize(pipe.delivered[expanded]));
            unpack(expanded++);
        }
    }
    check(cudaStreamSynchronize(pipe.down));
    if (measure && ok) {
        float ms = 0.f;
        check(cudaEventElapsedTime(&ms, pipe.begin_copy, pipe.end_copy));
        pipe.compact_output = ms * 8500000.f > float((h / bands) * w) * 8.f;
        pipe.tested = true;
    }
    if (!ok || flags[0]) {
        check(cudaStreamSynchronize(upload));
        check(cudaStreamSynchronize(stream));
        check(cudaStreamSynchronize(attention));
        return false;
    }
    // No dependent transfer remains in flight. Replay only strips that
    // were too sharp for the shortened integrator, from the packed input.
    bool reran = false;
    for (int b = 0; b < bands; ++b) {
        if (!flags[1 + b]) continue;
        run_band(b, true);
        reran = true;
    }
    if (reran) {
        check(cudaGetLastError());
        if (compact) check(cudaMemcpyAsync(flags, guard, sizeof(int), cudaMemcpyDeviceToHost, pipe.down));
        check(cudaStreamSynchronize(pipe.down));
        if (compact && flags[0]) return false;
        if (compact)
            for (int b = 0; b < bands; ++b)
                if (flags[1 + b]) unpack(b);
    }
    if (local) sites.overlay(pipe.patch_host.data, out, h, w);
    std::copy(pinned_e, pinned_e + n, energy);
    return !accuracy.needs_refinement(energy, coords, n, w, steps, dt, 2.);
}
