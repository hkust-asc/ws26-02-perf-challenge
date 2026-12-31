#pragma once

template <int D, int parts>
void dispatch_parts(Pipeline& pipe, Workspace& ws, int n, int d, int padded, int mid, float margin,
                    bool initial) {
    constexpr int warps = 4;
    int blocks = (initial ? mid : 2 * padded - mid) / (warps * 16) * parts;
    screen<D, warps, parts><<<blocks, warps * 32, 0, ws.stream>>>(
        pipe.queries.ptr, pipe.keys.ptr, pipe.offsets.ptr, pipe.masks.ptr, pipe.num.ptr, pipe.stats.ptr, n,
        padded, margin, mid, initial);
    if (!initial) {
        combine<D, parts><<<n, 128, 0, ws.stream>>>(pipe.masks.ptr, pipe.stats.ptr, pipe.offsets.ptr,
                                                    pipe.num.ptr, pipe.sorted.ptr, ws.q.ptr, ws.energy.ptr,
                                                    n, d, padded, pipe.guard.ptr);
    }
    check(cudaGetLastError());
}

template <int D>
void dispatch(Pipeline& pipe, Workspace& ws, int n, int d, int padded, int mid, float margin,
              bool initial) {
    // Split when the initial launch would have at most one block per SM.
    // Both launches must use the same partition count for the partial sums.
    if (mid / 64 <= pipe.sms)
        dispatch_parts<D, 2>(pipe, ws, n, d, padded, mid, margin, initial);
    else
        dispatch_parts<D, 1>(pipe, ws, n, d, padded, mid, margin, initial);
}

bool tensor_energy(Pipeline& pipe, Workspace& ws, const double* p, const double* m, int n, int d,
                   bool concentrated) {
    auto stream = ws.stream;
    auto upload = ws.copy;
    const int nd = n * d;
    const int dim = ((d + 31) / 32) * 32;
    const int padded = ((n + 63) / 64) * 64;
    const int mid = (padded / 128) * 64;
    constexpr int chunk = 65536;
    auto tmp = pipe.stage.reserve(16 * chunk);
    auto fixed = pipe.packed_p.reserve(nd);
    auto sorted = pipe.sorted.reserve(n * dim);
    auto order = pipe.order.reserve(padded);
    auto keys = pipe.keys.reserve(padded * dim / 4);
    auto queries = pipe.queries.reserve(padded * dim / 4);
    auto offsets = pipe.offsets.reserve(padded);
    auto moment = pipe.moment.reserve(4);
    check(cudaMemsetAsync(moment, 0, 4 * sizeof(float), stream));
    pipe.stats.reserve(4 * padded);
    pipe.num.reserve(4 * padded * dim);
    pipe.masks.reserve(size_t(padded) * padded / 32);
    double* P = ws.p.reserve(nd);
    double* Q = ws.q.reserve(nd);
    double* M = ws.m.reserve(d * d);
    auto gram = pipe.gram.reserve(d * d);
    check(cudaMemcpyAsync(M, m, d * d * sizeof(double), cudaMemcpyHostToDevice, stream));
    const double scale = 1. / std::sqrt(double(d)), zero = 0.;
    // A small deposit beside a negative cell may need a tighter error
    // budget than the returned energy. Many contributions to one cell
    // make this cancellation less likely. These margins are empirical.
    const float margin = concentrated ? 6.05f : 8.15f;
    int slot = 0;
    for (int part = 0; part < 2; ++part) {
        int first = part ? mid : 0;
        int rows = part ? n - mid : mid;
        int length = part ? padded - mid : mid;
        int start = first * d;
        for (int i = start; i < start + rows * d; i += chunk) {
            int size = std::min(start + rows * d - i, chunk);
            auto stage = tmp + 4 * slot * chunk;
            check(cudaEventSynchronize(pipe.reusable[slot]));
            if (!pack_features(p + i, stage, size)) {
                check(cudaStreamSynchronize(upload));
                check(cudaStreamSynchronize(stream));
                return false;
            }
            check(cudaMemcpyAsync(fixed + i, stage, size * 4, cudaMemcpyHostToDevice, upload));
            check(cudaEventRecord(pipe.reusable[slot], upload));
            slot = (slot + 1) % 4;
        }
        pipe.uploaded(upload, stream);
        unpack_p<<<(rows * d + 255) / 256, 256, 0, stream>>>(fixed + start, P + start, rows * d);
        check(cublasDgemm(ws.blas, CUBLAS_OP_N, CUBLAS_OP_N, d, rows, d, &scale, M, d, P + start, d, &zero,
                          Q + start, d));
        const double one = 1.;
        check(cublasDgemm(ws.blas, CUBLAS_OP_N, CUBLAS_OP_T, d, d, rows, &one, P + start, d, P + start, d,
                          &zero, gram, d));
        sort_keys<<<length / 32, 1024, 0, stream>>>(fixed + start, sorted + first * dim, order + first,
                                                    rows, d, dim, length, pipe.guard.ptr, first,
                                                    moment + 2 * part, gram);
        encode<<<length / 8, 256, 0, stream>>>(P, Q, keys, queries, offsets, order, n, d, dim, padded,
                                               first, moment + 2 * part, rows * d,
                                               float(std::sqrt(2 * std::log(n / 96.))), pipe.guard.ptr);
        if (dim == 64)
            dispatch<64>(pipe, ws, n, d, padded, mid, margin, !part);
        else if (dim == 96)
            dispatch<96>(pipe, ws, n, d, padded, mid, margin, !part);
        else
            dispatch<128>(pipe, ws, n, d, padded, mid, margin, !part);
    }
    return true;
}
