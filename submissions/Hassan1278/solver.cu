// LegacyFlow solver: connects the three stages and exports the C interface used by solution.py.
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "attention.cuh"
#include "common.cuh"
#include "deposition.cuh"
#include "extrapolation.cuh"
#include "spectral.cuh"
#include "stencil.cuh"
#include "transfer.cuh"

constexpr double kFp32GridLimit = 1.6;        // largest initial cell for the FP32 stencil
constexpr double kFastLink = 6e9;             // bytes per second from which results are downloaded as FP64

constexpr size_t kMinStripCells = size_t{1} << 19;
constexpr int kMaxStrips = 8;
constexpr int kStripToGhostRatio = 6;         // a strip is at least this many times as tall as one ghost zone

// Inputs and outputs of one call. All arrays are row-major.
struct Problem {
    const double *P, *M, *grid;
    const int64_t *coords;
    int N, D, H, W, steps;
    double dt;
    double *final_grid, *energy;
    bool grid_is_pinned;                      // final_grid is page-locked, so the GPU can write to it directly
    size_t cells() const { return static_cast<size_t>(H) * W; }
};

class Solver {
public:
    int solve(const Problem &problem);

private:
    int initialize();
    int prepare();
    int compute_energies();
    int deposit(double *grid);
    int upload_rows(size_t begin, size_t end);
    int strip_count() const;
    int solve_in_strips(bool &accepted);
    int solve_whole_grid();
    int solve_fp64();
    int run_extrapolation(float *current, float *next, int rows, bool is_strip, float *&result);
    int run_spectral(float *&current, float *&next, bool &accepted);
    int read_max_deposit_while_uploading(size_t &uploaded);
    int read_status(int which, float &value);
    int download_whole_grid(const float *grid);

    enum Status { kMaxDeposit, kMaxResidualSeen, kStatusCount };     // floats, stored as their bits

    Problem problem_;
    ExtrapolationPlan plan_;
    SpectralPlan spectral_plan_;
    bool fp32_attention_, direct_download_, grid_uploaded_;
    double max_initial_cell_;
    float max_deposit_, residual_;

    // Upload, computation and download overlap on separate streams.
    cudaStream_t upload_ = nullptr, compute_ = nullptr, download_ = nullptr;
    cudaEvent_t order_event_ = nullptr, max_deposit_ready_ = nullptr;
    std::vector<cudaEvent_t> strip_ready_;

    Attention attention_;
    SpectralIntegrator spectral_;
    StagingRing staging_;
    PinnedArena arena_, fp64_arena_;
    float *pinned_max_deposit_ = nullptr;
    DeviceBuffer<int64_t> coords_;
    DeviceBuffer<double> grid_fp64_, scratch_fp64_;
    DeviceBuffer<float> initial_grid_, buffer_a_, buffer_b_;
    DeviceBuffer<float4> state_;              // cells with their remembered rates, two copies
    DeviceBuffer<int> status_;
};

int Solver::initialize() {
    if (upload_) return 0;
    CHECK(cudaStreamCreateWithFlags(&compute_, cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithFlags(&download_, cudaStreamNonBlocking));
    CHECK(cudaEventCreateWithFlags(&order_event_, cudaEventDisableTiming));
    CHECK(cudaEventCreateWithFlags(&max_deposit_ready_, cudaEventDisableTiming));
    CHECK(cudaMallocHost(reinterpret_cast<void **>(&pinned_max_deposit_), sizeof(float)));
    CHECK(staging_.initialize());
    CHECK(attention_.initialize(compute_));
    CHECK(cudaStreamCreateWithFlags(&upload_, cudaStreamNonBlocking));
    return 0;
}

int Solver::prepare() {
    const size_t cells = problem_.cells();
    CHECK(attention_.reserve(problem_.N, problem_.D));
    CHECK(coords_.reserve(2 * static_cast<size_t>(problem_.N)));
    CHECK(grid_fp64_.reserve(cells));
    CHECK(initial_grid_.reserve(cells));
    CHECK(buffer_a_.reserve(cells));
    CHECK(status_.reserve(kStatusCount));
    CHECK(arena_.reserve(PinnedArena::bytes_for<double>(problem_.N) + PinnedArena::bytes_for<float>(cells)));
    grid_uploaded_ = false;
    max_initial_cell_ = 0;
    max_deposit_ = residual_ = 0;
    return 0;
}

int Solver::solve(const Problem &problem) {
    problem_ = problem;
    CHECK(initialize());
    CHECK(prepare());
    CHECK(compute_energies());

    direct_download_ = problem_.grid_is_pinned && download_bandwidth() > kFastLink;
    plan_ = plan_extrapolation(problem_.steps, problem_.dt);
    spectral_plan_ = plan_spectral(problem_.H, problem_.W, problem_.steps, problem_.dt, plan_.cost);
    CHECK(cudaMemsetAsync(status_.data, 0, kStatusCount * sizeof(int), compute_));

    bool accepted = false;
    if (spectral_plan_.jumps.empty() && strip_count() > 1) CHECK(solve_in_strips(accepted));
    if (!accepted) CHECK(solve_whole_grid());
    CHECK(cudaGetLastError());
    return 0;
}

// ---- Stages 1 and 2 ----

int Solver::compute_energies() {
    const int N = problem_.N, D = problem_.D;
    double max_value = 0;
    CHECK(staging_.upload(problem_.P, attention_.keys.data, static_cast<size_t>(N) * D, upload_, &max_value));
    CHECK(staging_.upload(problem_.M, attention_.metric.data, static_cast<size_t>(D) * D, upload_, &max_value));
    CHECK(staging_.upload(problem_.coords, coords_.data, 2 * static_cast<size_t>(N), upload_));
    CHECK(order_streams(upload_, compute_, order_event_));
    fp32_attention_ = N > kFp32MinParticles && max_value <= kFp32ValueLimit;
    CHECK(attention_.project_queries(fp32_attention_));
    return attention_.compute_energies(fp32_attention_);
}

int Solver::deposit(double *grid) {
    deposit_energies<<<blocks_for(problem_.N), kBlockSize, 0, compute_>>>(grid, coords_.data, attention_.energy.data,
                                                                          problem_.N, problem_.W);
    return 0;
}

int Solver::upload_rows(size_t begin, size_t end) {      // a range of cells of the initial grid, as FP32
    return staging_.upload(problem_.grid + begin, initial_grid_.data + begin, end - begin, upload_, &max_initial_cell_);
}

int Solver::read_status(int which, float &value) {
    CHECK(cudaMemcpyAsync(&value, status_.data + which, sizeof(value), cudaMemcpyDeviceToHost, compute_));
    CHECK(cudaStreamSynchronize(compute_));
    return 0;
}

// ---- Stage 3 on one grid or strip ----

// Runs plan_. A strip has wrong values at its upper and lower edge after each pass, one row per
// evaluation. These rows are cut off, so exactly the rows without ghost zones remain at the end.
int Solver::run_extrapolation(float *current, float *next, int rows, bool is_strip, float *&result) {
    const int W = problem_.W;
    float *spare = current;
    for (int left = plan_.full_updates; left > 0; left -= kUpdatesPerPass) {
        const int updates = std::min(left, kUpdatesPerPass), invalid = is_strip ? updates : 0;
        launch_stencil_pass(current, next, rows, W, updates, static_cast<float>(problem_.dt), compute_);
        current = next + static_cast<size_t>(invalid) * W;
        rows -= 2 * invalid;
        std::swap(next, spare);
    }
    if (!plan_.passes.empty()) {
        const size_t cells = static_cast<size_t>(rows) * W;
        CHECK(state_.reserve(2 * cells));
        float4 *current_state = nullptr, *next_state = state_.data, *spare_state = state_.data + cells;
        for (ExtrapolationPass &pass : plan_.passes) {
            pass.invalid_rows = is_strip ? pass.count : 0;
            launch_extrapolation_pass(current, next, current_state, next_state, rows, W, pass,
                                      status_.data + kMaxResidualSeen, compute_);
            const size_t offset = static_cast<size_t>(pass.invalid_rows) * W;
            if (pass.last) current = next + offset;
            current_state = next_state + offset;
            rows -= 2 * pass.invalid_rows;
            std::swap(next_state, spare_state);
        }
    }
    result = current;
    return 0;
}

// `accepted` is false if a residual was too large. `current` is then the field at plan.first_step.
int Solver::run_spectral(float *&current, float *&next, bool &accepted) {
    const int H = problem_.H, W = problem_.W;
    const float dt = static_cast<float>(problem_.dt);
    CHECK(spectral_.prepare(H, W, compute_));
    advance_grid(current, next, H, W, spectral_plan_.first_step - (kSamples - 1) * spectral_plan_.sample_gap, dt, compute_);
    for (int s = 0; s < kSamples; s++) {
        if (s > 0) advance_grid(current, next, H, W, spectral_plan_.sample_gap, dt, compute_);
        CHECK(spectral_.add_sample(current, problem_.dt));
    }
    float residual = 0;
    CHECK(spectral_.run(current, spectral_plan_, problem_.dt, residual));
    accepted = residual <= kMaxSpectralResidual;
    if (accepted) current = spectral_.result();
    return 0;
}

// ---- Large grids: overlapping strips ----

int Solver::strip_count() const {
    const int by_ghost_rows = problem_.H / (kStripToGhostRatio * std::max(plan_.evaluations, 1));
    const int by_size = static_cast<int>(problem_.cells() / kMinStripCells);
    return std::min({by_ghost_rows, by_size, kMaxStrips});
}

// The largest deposit decides when extrapolation may start. Rows are uploaded while the GPU computes it.
int Solver::read_max_deposit_while_uploading(size_t &uploaded) {
    find_max_deposit<<<blocks_for(problem_.N), kBlockSize, 0, compute_>>>(grid_fp64_.data, coords_.data, problem_.N,
                                                                          problem_.W, status_.data + kMaxDeposit);
    CHECK(cudaMemcpyAsync(pinned_max_deposit_, status_.data + kMaxDeposit, sizeof(float), cudaMemcpyDeviceToHost, compute_));
    CHECK(cudaEventRecord(max_deposit_ready_, compute_));
    while (uploaded < problem_.cells() / 2 && cudaEventQuery(max_deposit_ready_) == cudaErrorNotReady) {
        CHECK(upload_rows(uploaded, uploaded + 2 * kChunk));
        uploaded += 2 * kChunk;
    }
    CHECK(cudaEventSynchronize(max_deposit_ready_));
    max_deposit_ = *pinned_max_deposit_;
    return 0;
}

// Uploads, computes and downloads strips in a pipeline. Each strip starts with one ghost row per
// evaluation on both sides, so the strips are independent. `accepted` is false if the problem needs
// FP64 or the extrapolation was not accurate enough.
int Solver::solve_in_strips(bool &accepted) {
    const int H = problem_.H, W = problem_.W;
    const size_t cells = problem_.cells();
    CHECK(scratch_fp64_.reserve(cells));
    CHECK(cudaMemsetAsync(grid_fp64_.data, 0, cells * sizeof(double), compute_));
    CHECK(deposit(grid_fp64_.data));

    size_t uploaded = 0;
    if (!plan_.passes.empty()) {
        CHECK(read_max_deposit_while_uploading(uploaded));
        plan_ = plan_extrapolation(problem_.steps, problem_.dt, max_deposit_);
    }
    if (plan_.full_updates > fp32_update_limit(problem_.dt)) return 0;
    const int ghost = plan_.evaluations, strips = std::max(strip_count(), 1);
    const int strip_height = (H + strips - 1) / strips;
    const size_t strip_cells = static_cast<size_t>(strip_height + 2 * ghost) * W;
    CHECK(buffer_a_.reserve(strip_cells));
    CHECK(buffer_b_.reserve(strip_cells));
    float *staging = direct_download_ ? nullptr : arena_.allocate<float>(cells);
    while (static_cast<int>(strip_ready_.size()) < strips) {
        cudaEvent_t event;
        CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        strip_ready_.push_back(event);
    }

    const size_t last_rows = static_cast<size_t>(std::max(H - ghost, 0)) * W;     // ghost rows above the first strip
    CHECK(upload_rows(last_rows, cells));
    for (int s = 0; s < strips; s++) {
        const int top = s * strip_height, rows = std::min(strip_height, H - top), padded_rows = rows + 2 * ghost;
        const size_t needed = std::min(last_rows, static_cast<size_t>(top + rows + ghost) * W);
        if (uploaded < needed) {
            CHECK(upload_rows(uploaded, needed));
            uploaded = needed;
        }
        CHECK(order_streams(upload_, compute_, order_event_));
        const size_t padded_cells = static_cast<size_t>(padded_rows) * W;
        assemble_strip<<<blocks_for(padded_cells), kBlockSize, 0, compute_>>>(
            initial_grid_.data, grid_fp64_.data, buffer_a_.data, H, W, top - ghost + H, padded_cells);
        float *result = nullptr;
        CHECK(run_extrapolation(buffer_a_.data, buffer_b_.data, padded_rows, true, result));

        const size_t offset = static_cast<size_t>(top) * W, count = static_cast<size_t>(rows) * W;
        if (direct_download_) {
            double *finished = scratch_fp64_.data + offset;
            cast_array<<<blocks_for(count), kBlockSize, 0, compute_>>>(result, finished, count);
            CHECK(order_streams(compute_, download_, order_event_));
            CHECK(cudaMemcpyAsync(problem_.final_grid + offset, finished, count * sizeof(double), cudaMemcpyDeviceToHost, download_));
        } else {
            float *finished = reinterpret_cast<float *>(scratch_fp64_.data) + offset;
            cast_array<<<blocks_for(count), kBlockSize, 0, compute_>>>(result, finished, count);
            CHECK(order_streams(compute_, download_, order_event_));
            CHECK(cudaMemcpyAsync(staging + offset, finished, count * sizeof(float), cudaMemcpyDeviceToHost, download_));
        }
        CHECK(cudaEventRecord(strip_ready_[s], download_));
    }
    grid_uploaded_ = true;

    for (int s = 0; s < strips; s++) {
        CHECK(cudaEventSynchronize(strip_ready_[s]));
        const size_t offset = static_cast<size_t>(s) * strip_height * W;
        if (!direct_download_)
            cast_on_host(staging + offset, problem_.final_grid + offset, std::min(static_cast<size_t>(strip_height) * W, cells - offset));
    }
    if (!plan_.passes.empty()) CHECK(read_status(kMaxResidualSeen, residual_));
    accepted = max_initial_cell_ <= kFp32GridLimit && residual_ <= kMaxResidual;
    if (accepted) return download(attention_.energy.data, problem_.energy, problem_.N, arena_, download_);
    arena_.rewind();
    return 0;
}

// ---- Small grids, very long runs and fallbacks: the whole grid at once ----

int Solver::solve_whole_grid() {
    const int H = problem_.H, W = problem_.W;
    const size_t cells = problem_.cells();
    const int update_limit = fp32_update_limit(problem_.dt);
    if (!grid_uploaded_) CHECK(upload_rows(0, cells));
    if (max_initial_cell_ > kFp32GridLimit) return solve_fp64();
    CHECK(order_streams(upload_, compute_, order_event_));

    // Deposits are accumulated in FP64, because thousands of particles can share one cell.
    cast_array<<<blocks_for(cells), kBlockSize, 0, compute_>>>(initial_grid_.data, grid_fp64_.data, cells);
    CHECK(deposit(grid_fp64_.data));
    cast_array<<<blocks_for(cells), kBlockSize, 0, compute_>>>(grid_fp64_.data, initial_grid_.data, cells);

    float *current = initial_grid_.data, *next = buffer_a_.data;
    int remaining = problem_.steps;
    if (!spectral_plan_.jumps.empty()) {
        bool accepted = false;
        CHECK(run_spectral(current, next, accepted));
        if (accepted) return download_whole_grid(current);
        remaining -= spectral_plan_.first_step;
    } else if (!plan_.passes.empty() && residual_ <= kMaxResidual) {
        find_max_deposit<<<blocks_for(problem_.N), kBlockSize, 0, compute_>>>(grid_fp64_.data, coords_.data, problem_.N, W,
                                                                              status_.data + kMaxDeposit);
        CHECK(read_status(kMaxDeposit, max_deposit_));
        plan_ = plan_extrapolation(problem_.steps, problem_.dt, max_deposit_);
        if (!plan_.passes.empty() && plan_.full_updates <= update_limit) {
            CHECK(buffer_b_.reserve(cells));             // the initial field is kept for a rejected result
            CHECK(cudaMemcpyAsync(buffer_b_.data, current, cells * sizeof(float), cudaMemcpyDeviceToDevice, compute_));
            float *result = nullptr;
            CHECK(run_extrapolation(buffer_b_.data, buffer_a_.data, H, false, result));
            CHECK(read_status(kMaxResidualSeen, residual_));
            if (residual_ <= kMaxResidual) return download_whole_grid(result);
        }
    }
    if (problem_.steps > update_limit) return solve_fp64();
    advance_grid(current, next, H, W, remaining, static_cast<float>(problem_.dt), compute_);
    return download_whole_grid(current);
}

int Solver::download_whole_grid(const float *grid) {
    const size_t cells = problem_.cells();
    if (direct_download_) {
        CHECK(scratch_fp64_.reserve(cells));
        cast_array<<<blocks_for(cells), kBlockSize, 0, compute_>>>(grid, scratch_fp64_.data, cells);
        CHECK(order_streams(compute_, download_, order_event_));
        CHECK(cudaMemcpyAsync(problem_.final_grid, scratch_fp64_.data, cells * sizeof(double), cudaMemcpyDeviceToHost, download_));
    } else {
        CHECK(order_streams(compute_, download_, order_event_));
        CHECK(download(grid, problem_.final_grid, cells, arena_, download_));
    }
    return download(attention_.energy.data, problem_.energy, problem_.N, arena_, download_);     // also waits for the grid
}

// For large initial values and for many small updates.
int Solver::solve_fp64() {
    const int H = problem_.H, W = problem_.W;
    const size_t cells = problem_.cells();
    CHECK(scratch_fp64_.reserve(cells));
    CHECK(fp64_arena_.reserve(PinnedArena::bytes_for<double>(cells)));
    CHECK(order_streams(compute_, upload_, order_event_));       // the grid may still be in use
    CHECK(staging_.upload(problem_.grid, grid_fp64_.data, cells, upload_));
    CHECK(order_streams(upload_, compute_, order_event_));
    const bool deposits_can_cancel = max_initial_cell_ > kFp32GridLimit;
    if (fp32_attention_ && deposits_can_cancel) CHECK(attention_.compute_energies(false));
    CHECK(deposit(grid_fp64_.data));

    double *current = grid_fp64_.data, *next = scratch_fp64_.data;
    const dim3 threads(32, 8), blocks((W + 31) / 32, (H + 7) / 8);
    for (int step = 0; step < problem_.steps; step++) {
        stencil_step_fp64<<<blocks, threads, 0, compute_>>>(current, next, H, W, problem_.dt);
        std::swap(current, next);
    }
    CHECK(order_streams(compute_, download_, order_event_));
    CHECK(download(current, problem_.final_grid, cells, fp64_arena_, download_));
    return download(attention_.energy.data, problem_.energy, problem_.N, arena_, download_);
}

// ---- C interface ----

extern "C" int legacyflow_solve(const double *P, const double *M, const double *grid, const int64_t *coords,
                                int N, int D, int H, int W, int steps, double dt,
                                double *final_grid, double *energy, int grid_is_pinned) {
    static Solver solver;       // keeps buffers and transform plans, never results
    return solver.solve({P, M, grid, coords, N, D, H, W, steps, dt, final_grid, energy, grid_is_pinned != 0});
}

extern "C" void *legacyflow_allocate_pinned(size_t bytes) {
    void *data = nullptr;
    return cudaMallocHost(&data, bytes) == cudaSuccess ? data : nullptr;
}

extern "C" void legacyflow_free_pinned(void *data) { cudaFreeHost(data); }
