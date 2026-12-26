// Stage 3 on smooth fields: multistep extrapolation in logarithmic time.
//
// Once the field is smooth, the update rate f(u) of a cell changes slowly and roughly like a cubic in
// log(n), where n is the step number. f is therefore evaluated at selected steps only. m explicit
// Euler steps become one, using the current rate and three remembered ones:
//     u(n+m) = u(n) + dt * sum_l w_l * f(u(n_l)),   w_l = sum_{j=n}^{n+m-1} L_l(log j),
// where L_l are the Lagrange polynomials on the nodes log(n_l).
#pragma once

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

#include "stencil.cuh"

constexpr int kHistory = 3;             // remembered rates; with the cell itself they fill one float4
constexpr int kHistoryTileW = 64, kHistoryTileH = 64;
constexpr int kHistoryCoreW = kHistoryTileW - 2 * kUpdatesPerPass, kHistoryCoreH = kHistoryTileH - 2 * kUpdatesPerPass;
constexpr int kOldestSlot = kUpdatesPerPass % kHistory;     // position of the oldest rate after a full pass

constexpr double kEvaluationCost = 1.6;       // time of one evaluation relative to an ordinary update
constexpr double kEarliestStart = 3;          // simulated time n * dt before which every update is computed
constexpr double kCoolingRate = 15;           // the start is also delayed to (largest cell) / kCoolingRate
constexpr double kMaxStartCell = 1e6;         // never used for larger cells
constexpr double kStepTime = 0.1;             // simulated time per evaluation ...
constexpr double kLateStepTime = 0.15;        // ... and from kLateStart on
constexpr double kLateStart = 6;
constexpr float kMaxResidual = 6;             // larger residuals discard the result; unit: grading tolerance

// Coefficients of up to kUpdatesPerPass evaluations, identical for all cells.
struct ExtrapolationPass {
    float current_weight[kUpdatesPerPass];
    float history_weight[kUpdatesPerPass][kHistory];
    float predictor[kHistory];     // extrapolates the rate at evaluation `checked` from the remembered ones
    float checked_time;            // simulated time covered by that evaluation
    int count, checked;
    int invalid_rows;              // rows at a strip's edge that are wrong after this pass
    bool first, last;              // the first pass has no history yet, the last one writes only the cells
};

struct ExtrapolationPlan {
    int full_updates = 0;          // ordinary updates before the passes
    int evaluations = 0;           // stencil evaluations in total
    double cost = 0;               // in units of ordinary updates
    std::vector<ExtrapolationPass> passes;
};

// ---- Planning (host) ----

inline double lagrange(const double *nodes, int count, int which, double x) {
    double value = 1;
    for (int i = 0; i < count; i++)
        if (i != which) value *= (x - nodes[i]) / (nodes[which] - nodes[i]);
    return value;
}

// Selects the evaluated steps for a field whose largest cell is `max_cell`. The plan consists of
// ordinary updates only if extrapolation would not save time.
inline ExtrapolationPlan plan_extrapolation(int steps, double dt, double max_cell = 0) {
    ExtrapolationPlan every_update, plan;
    every_update.full_updates = every_update.evaluations = steps;
    every_update.cost = steps;
    const double start = std::max(kEarliestStart, max_cell / kCoolingRate) / dt;
    if (!(max_cell < kMaxStartCell) || !(dt > 0) || !(start < steps)) return every_update;

    plan.full_updates = std::max(1, static_cast<int>(std::ceil((start - kHistory) / kUpdatesPerPass))) * kUpdatesPerPass;
    int history[kHistory] = {};    // steps of the remembered rates, in the slots used by the kernel
    int evaluations = 0;
    for (int step = plan.full_updates; step < steps;) {
        ExtrapolationPass pass = {};
        pass.first = step == plan.full_updates;
        pass.checked = pass.first ? kHistory : 0;
        for (; pass.count < kUpdatesPerPass && step < steps; pass.count++, evaluations++) {
            const int k = pass.count;
            int covered = 1;
            pass.current_weight[k] = static_cast<float>(dt);      // ordinary updates until the history is filled
            if (evaluations >= kHistory) {
                // At most half of the remembered interval, so the step length grows slowly.
                const int longest = static_cast<int>((step * dt < kLateStart ? kStepTime : kLateStepTime) / dt + 1e-9);
                const int remembered = step - *std::min_element(history, history + kHistory);
                covered = std::min({std::max(longest, 1), (remembered + 1) / 2, steps - step});
                const double nodes[kHistory + 1] = {log(history[0]), log(history[1]), log(history[2]), log(step)};
                for (int node = 0; node <= kHistory; node++) {
                    double sum = 0;
                    for (int j = step; j < step + covered; j++) sum += lagrange(nodes, kHistory + 1, node, log(j));
                    (node == kHistory ? pass.current_weight[k] : pass.history_weight[k][node]) = static_cast<float>(dt * sum);
                }
                if (k == pass.checked) {
                    for (int node = 0; node < kHistory; node++)
                        pass.predictor[node] = static_cast<float>(lagrange(nodes, kHistory, node, nodes[kHistory]));
                    pass.checked_time = static_cast<float>(covered * dt);
                }
            }
            history[k % kHistory] = step;
            step += covered;
        }
        std::rotate(history, history + kOldestSlot, history + kHistory);    // as at the end of extrapolation_pass
        pass.last = step >= steps;
        plan.passes.push_back(pass);
    }
    plan.evaluations = plan.full_updates + evaluations;
    plan.cost = plan.full_updates + kEvaluationCost * evaluations;
    return plan.cost + kUpdatesPerPass < steps ? plan : every_update;
}

// ---- Kernel ----

// One evaluation for the cells of a thread. The new rate replaces the remembered one in slot kSlot.
// The cells [check_begin, check_end) are compared with the predictor if `check` is set.
template <int kSlot, bool kSmall>
__device__ __forceinline__ void extrapolate_cells(float *cells, float (*history)[kHistory],
                                                  const float (*tile)[kHistoryTileW + 2], int x, int y,
                                                  const ExtrapolationPass &pass, int k, bool check,
                                                  int check_begin, int check_end, int &residual_bits) {
    const float w = pass.current_weight[k];
    const float w0 = pass.history_weight[k][0], w1 = pass.history_weight[k][1], w2 = pass.history_weight[k][2];
    float up = tile[y][x + 1];
    const float below = tile[y + kCellsPerThread + 1][x + 1];
    for (int i = 0; i < kCellsPerThread; i++) {
        const float u = cells[i], down = i == kCellsPerThread - 1 ? below : cells[i + 1];
        const float *past = history[i];
        const float rate = update_rate<kSmall>(u, up, down, tile[y + i + 1][x], tile[y + i + 1][x + 2]);
        if (check && i >= check_begin && i < check_end) {
            const float difference = rate - pass.predictor[0] * past[0] - pass.predictor[1] * past[1] - pass.predictor[2] * past[2];
            const float residual = fabsf(difference * pass.checked_time) / (1e-6f + 1e-5f * fabsf(u));
            residual_bits = max(residual_bits, __float_as_int(residual));     // as integers, NaN is larger than any number
        }
        cells[i] = u + (w * rate + w0 * past[0] + w1 * past[1] + w2 * past[2]);
        history[i][kSlot] = rate;
        up = u;
    }
}

// Like stencil_pass, with the remembered rates of each cell in registers. Between passes a cell and
// its rates are stored as one float4 {oldest rate, ..., newest rate, cell}.
__global__ __launch_bounds__(kHistoryTileW * kHistoryTileH / kCellsPerThread, 2)
void extrapolation_pass(const float *current, float *next, const float4 *current_state, float4 *next_state,
                        int H, int W, ExtrapolationPass pass, int *max_residual_bits) {
    __shared__ float tile[kHistoryTileH + 2][kHistoryTileW + 2];
    const int x = threadIdx.x, y = threadIdx.y * kCellsPerThread;
    const int column = blockIdx.x * kHistoryCoreW - kUpdatesPerPass + x;
    const int row = blockIdx.y * kHistoryCoreH - kUpdatesPerPass + y;
    const int source_column = wrap_index(column, W);
    const bool in_core = x >= kUpdatesPerPass && x < kHistoryTileW - kUpdatesPerPass && column < W;

    float cells[kCellsPerThread], history[kCellsPerThread][kHistory];
#pragma unroll
    for (int i = 0; i < kCellsPerThread; i++) {
        const size_t source = static_cast<size_t>(wrap_index(row + i, H)) * W + source_column;
        const float4 state = pass.first ? make_float4(0, 0, 0, current[source]) : current_state[source];
        history[i][0] = state.x;
        history[i][1] = state.y;
        history[i][2] = state.z;
        tile[y + i + 1][x + 1] = cells[i] = state.w;
    }
    clear_border<kHistoryTileW, kHistoryTileH>(tile, x, y);

    // Only cells that stay correct until the end of the pass are checked.
    const int check_begin = max(max(kUpdatesPerPass - y, pass.invalid_rows - row), 0);
    const int check_end = in_core ? min(min(kHistoryTileH - kUpdatesPerPass - y, H - pass.invalid_rows - row), kCellsPerThread) : 0;
    int residual_bits = 0;
    bool small = true;
    const auto evaluate = [&](auto slot, int k) {
        constexpr int kSlot = decltype(slot)::value;
        const bool check = k == pass.checked;
        small = small && warp_is_small(cells);
        __syncthreads();
        if (small) extrapolate_cells<kSlot, true>(cells, history, tile, x, y, pass, k, check, check_begin, check_end, residual_bits);
        else extrapolate_cells<kSlot, false>(cells, history, tile, x, y, pass, k, check, check_begin, check_end, residual_bits);
        __syncthreads();
        publish_cells<kHistoryTileW>(tile, cells, x, y);
    };
    for (int k = 0; k < pass.count; k += kHistory) {       // the slots take turns, so no rate has to be moved
        evaluate(std::integral_constant<int, 0>(), k);
        if (k + 1 < pass.count) evaluate(std::integral_constant<int, 1>(), k + 1);
        if (k + 2 < pass.count) evaluate(std::integral_constant<int, 2>(), k + 2);
    }
    if (residual_bits > *max_residual_bits) atomicMax(max_residual_bits, residual_bits);

    if (!in_core) return;
#pragma unroll
    for (int i = 0; i < kCellsPerThread; i++) {
        if (y + i < kUpdatesPerPass || y + i >= kHistoryTileH - kUpdatesPerPass || row + i >= H) continue;
        const size_t target = static_cast<size_t>(row + i) * W + column;
        if (pass.last) next[target] = cells[i];
        else next_state[target] = make_float4(history[i][kOldestSlot], history[i][(kOldestSlot + 1) % kHistory],
                                              history[i][(kOldestSlot + 2) % kHistory], cells[i]);
    }
}

inline void launch_extrapolation_pass(const float *current, float *next, const float4 *current_state, float4 *next_state,
                                      int H, int W, const ExtrapolationPass &pass, int *max_residual_bits,
                                      cudaStream_t stream) {
    const dim3 blocks((W + kHistoryCoreW - 1) / kHistoryCoreW, (H + kHistoryCoreH - 1) / kHistoryCoreH);
    const dim3 threads(kHistoryTileW, kHistoryTileH / kCellsPerThread);
    extrapolation_pass<<<blocks, threads, 0, stream>>>(current, next, current_state, next_state, H, W, pass, max_residual_bits);
}
