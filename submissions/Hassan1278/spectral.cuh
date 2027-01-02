// Stage 3 for very long runs: exponential multistep integration in Fourier space.
//
// The update is split into u -> (1 - 0.05 dt) u + 0.2 dt laplacian(u) + g(u). In Fourier space any
// number of linear updates is one multiplication per mode. The nonlinear remainder g(u) is sampled at
// a few steps only; between and beyond them it is modelled as (decay like u^3) * (polynomial in log n).
#pragma once

#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "stencil.cuh"

constexpr int kSamples = 5;              // samples of the remainder used for one estimate
constexpr int kChebyshevTerms = 24;      // terms of each weight as a function of the stencil's symbol
constexpr double kSpectralStart = 10;    // simulated time after which the field is smooth enough
constexpr double kJumpFraction = 0.12;   // a jump covers this fraction of the steps computed so far
constexpr double kMaxJumpTime = 12;      // limit of the Chebyshev expansion, in simulated time
constexpr double kMaxSpectralResidual = 40;
constexpr int kJumpCost = 24;            // one jump takes about as long as this many ordinary updates

struct SpectralPlan {
    int first_step = 0;                  // ordinary updates before the first jump
    int sample_gap = kUpdatesPerPass;    // steps between the initial samples
    std::vector<int> jumps;              // steps covered by each jump; empty: do not use this method
};

// `best_cost` is the cost of the fastest alternative in units of ordinary updates.
inline SpectralPlan plan_spectral(int H, int W, int steps, double dt, double best_cost) {
    SpectralPlan plan;
    for (int size : {H, W}) {            // other transform sizes are slow
        for (int factor : {2, 3, 5, 7}) while (size % factor == 0) size /= factor;
        if (size != 1) return plan;
    }
    if (!(kSpectralStart / dt < steps)) return plan;
    const int start = static_cast<int>(kSpectralStart / dt);
    plan.first_step = std::max((start + kUpdatesPerPass - 1) / kUpdatesPerPass * kUpdatesPerPass, kSamples * kUpdatesPerPass);
    plan.sample_gap = std::max(kUpdatesPerPass, plan.first_step / 16 / kUpdatesPerPass * kUpdatesPerPass);
    for (int step = plan.first_step; step < steps;) {
        const int left = steps - step;
        int jump = std::min({left, std::max(1, static_cast<int>(kJumpFraction * step)),
                             std::max(1, static_cast<int>(kMaxJumpTime / dt))});
        if (left > jump && left - jump < jump / 2) jump = (left + 1) / 2;     // avoid a very short last jump
        plan.jumps.push_back(jump);
        step += jump;
    }
    const double cost = plan.first_step + (static_cast<int>(plan.jumps.size()) + 3) * kJumpCost;
    if (cost >= best_cost || plan.first_step > fp32_update_limit(dt)) plan.jumps.clear();
    return plan;
}

// ---- Weights of a jump (host) ----

// Weights of the samples for the remainder at another step: Lagrange polynomials in log(n), times the
// decay of a cubic term under the linear part.
class RemainderModel {
public:
    RemainderModel(const double *sample_steps, double from, double dt) : decay(pow(1 - 0.05 * dt, 3)) {
        for (int s = 0; s < kSamples; s++) nodes_[s] = log(sample_steps[s]);
        for (int s = 0; s < kSamples; s++) {
            scale_[s] = pow(decay, from - sample_steps[s]);
            for (int i = 0; i < kSamples; i++) if (i != s) scale_[s] /= nodes_[s] - nodes_[i];
        }
    }

    // `decayed` is the decay between the constructor's `from` and `step`.
    void weights_at(double step, double decayed, double *weights) const {
        const double x = log(step);
        for (int s = 0; s < kSamples; s++) {
            weights[s] = scale_[s] * decayed;
            for (int i = 0; i < kSamples; i++) if (i != s) weights[s] *= x - nodes_[i];
        }
    }

    const double decay;                  // per step

private:
    double nodes_[kSamples], scale_[kSamples];
};

// Chebyshev coefficients that map a mode's symbol to the weights of its state and of the samples.
struct JumpWeights { float state[kChebyshevTerms], samples[kSamples][kChebyshevTerms]; };

// Sums a jump over `jump` steps at the Chebyshev nodes and converts the values to coefficients.
inline JumpWeights jump_weights(int from, int jump, const double *sample_steps, double dt) {
    static const std::vector<double> transform = [] {
        std::vector<double> matrix(kChebyshevTerms * kChebyshevTerms);
        for (int t = 0; t < kChebyshevTerms; t++)
            for (int k = 0; k < kChebyshevTerms; k++)
                matrix[t * kChebyshevTerms + k] = (t ? 2.0 : 1.0) / kChebyshevTerms * cos(M_PI * t * (k + 0.5) / kChebyshevTerms);
        return matrix;
    }();
    double factor[kChebyshevTerms];      // linear part of one update at each node
    for (int k = 0; k < kChebyshevTerms; k++)
        factor[k] = 1 + dt * (0.8 * (cos(M_PI * (k + 0.5) / kChebyshevTerms) - 1) - 0.05);

    double sums[kSamples][kChebyshevTerms] = {}, weights[kSamples], decayed = 1;
    const RemainderModel model(sample_steps, from, dt);
    for (int j = 0; j < jump; j++, decayed *= model.decay) {
        model.weights_at(from + j, decayed, weights);
        for (int s = 0; s < kSamples; s++)
            for (int k = 0; k < kChebyshevTerms; k++) sums[s][k] = sums[s][k] * factor[k] + weights[s];
    }
    for (int k = 0; k < kChebyshevTerms; k++) factor[k] = pow(factor[k], jump);

    JumpWeights result;
    for (int t = 0; t < kChebyshevTerms; t++) {
        double state = 0, samples[kSamples] = {};
        for (int k = 0; k < kChebyshevTerms; k++) {
            const double entry = transform[t * kChebyshevTerms + k];
            state += entry * factor[k];
            for (int s = 0; s < kSamples; s++) samples[s] += entry * sums[s][k];
        }
        result.state[t] = static_cast<float>(state);
        for (int s = 0; s < kSamples; s++) result.samples[s][t] = static_cast<float>(samples[s]);
    }
    return result;
}

// ---- Kernels ----

template <class T>
struct SampleSet { const T *data[kSamples]; };
struct SamplePredictor { float weights[kSamples]; };

// Stores g(u) of the field. If `covered_steps` is not zero, it is also compared with the prediction
// from the earlier samples, relative to the grading tolerance.
__global__ void sample_remainder(const float *field, float *remainder, SampleSet<float> earlier, SamplePredictor predictor,
                                 size_t cells, float dt, float covered_steps, int *max_residual_bits) {
    constexpr int kCells = 16;           // per thread
    int residual_bits = 0;
    for (int k = 0; k < kCells; k++) {
        const size_t i = (static_cast<size_t>(blockIdx.x) * kCells + k) * kBlockSize + threadIdx.x;
        if (i >= cells) break;
        const float u = field[i], t = u * u;
        const float value = dt * (t <= 4.0f ? u * t * reaction_polynomial(t) : reaction_exact(u) + 0.05f * u);
        remainder[i] = value;
        if (covered_steps == 0) continue;
        float predicted = 0;
        for (int s = 0; s < kSamples; s++) predicted += predictor.weights[s] * earlier.data[s][i];
        const float residual = fabsf(covered_steps * (value - predicted)) / (1e-6f + 1e-5f * fabsf(u));
        residual_bits = max(residual_bits, __float_as_int(residual));         // as integers, NaN is larger than any number
    }
    if (covered_steps == 0) return;
    for (int half = 16; half > 0; half /= 2) residual_bits = max(residual_bits, __shfl_down_sync(0xffffffffu, residual_bits, half));
    if (threadIdx.x % 32 == 0) atomicMax(max_residual_bits, residual_bits);
}

// Clenshaw's recurrence.
__device__ __forceinline__ float chebyshev_sum(const float *coefficients, float x) {
    float b1 = 0, b2 = 0;
    for (int k = kChebyshevTerms - 1; k > 0; k--) {
        const float b0 = 2 * x * b1 - b2 + coefficients[k];
        b2 = b1;
        b1 = b0;
    }
    return x * b1 - b2 + coefficients[0];
}

// Corrects the state with the weights of the finished jump, which now include the newest sample, and
// predicts the state after the next jump.
__global__ void jump_modes(cufftComplex *state, cufftComplex *predicted, SampleSet<cufftComplex> samples, int H, int W,
                           JumpWeights corrector, JumpWeights predictor) {
    const int modes = W / 2 + 1, i = blockIdx.x * blockDim.x + threadIdx.x, row = i / modes, column = i % modes;
    if (row >= H) return;
    const float symbol = 0.5f * (cospif(2.0f * row / H) + cospif(2.0f * column / W));
    float w = chebyshev_sum(corrector.state, symbol);
    float re = w * state[i].x, im = w * state[i].y, next_re = 0, next_im = 0;
    for (int s = 0; s < kSamples; s++) {
        const cufftComplex sample = samples.data[s][i];
        w = chebyshev_sum(corrector.samples[s], symbol);
        re += w * sample.x;
        im += w * sample.y;
        w = chebyshev_sum(predictor.samples[s], symbol);
        next_re += w * sample.x;
        next_im += w * sample.y;
    }
    state[i].x = re;
    state[i].y = im;
    w = chebyshev_sum(predictor.state, symbol);
    const float scale = 1.0f / (static_cast<float>(H) * W);      // cuFFT transforms are not normalized
    predicted[i].x = scale * (w * re + next_re);
    predicted[i].y = scale * (w * im + next_im);
}

// ---- Integrator ----

class SpectralIntegrator {
public:
    int prepare(int H, int W, cudaStream_t stream) {
        stream_ = stream;
        const size_t cells = static_cast<size_t>(H) * W, modes = static_cast<size_t>(H) * (W / 2 + 1);
        for (auto &buffer : remainders_) CHECK(buffer.reserve(cells));
        for (auto &buffer : spectra_) CHECK(buffer.reserve(modes));
        CHECK(field_.reserve(cells));
        CHECK(state_.reserve(modes));
        CHECK(predicted_.reserve(modes));
        CHECK(max_residual_.reserve(1));
        CHECK(cudaMemsetAsync(max_residual_.data, 0, sizeof(int), stream_));
        for (const Transforms &known : transforms_) {
            if (known.H == H && known.W == W) {
                current_ = known;
                return 0;
            }
        }
        current_ = {H, W, 0, 0};
        CHECK(cufftPlan2d(&current_.forward, H, W, CUFFT_R2C));
        CHECK(cufftSetStream(current_.forward, stream_));
        CHECK(cufftPlan2d(&current_.inverse, H, W, CUFFT_C2R));
        CHECK(cufftSetStream(current_.inverse, stream_));
        transforms_.push_back(current_);
        return 0;
    }

    // Must be called for the kSamples steps before run(), oldest first.
    int add_sample(const float *field, double dt) { return add_sample(field, dt, 0, SamplePredictor{}); }

    // Integrates from `field` at plan.first_step to the end. The result is in result(). `max_residual`
    // is the largest residual; if already the first jump exceeds the limit, the rest is skipped.
    int run(float *field, const SpectralPlan &plan, double dt, float &max_residual) {
        double sample_steps[kSamples], weights[kSamples];
        for (int s = 0; s < kSamples; s++) sample_steps[s] = plan.first_step - s * plan.sample_gap;
        CHECK(cufftExecR2C(current_.forward, field, state_.data));
        JumpWeights corrector = {};
        corrector.state[0] = 1;                                  // identity: there is no jump to correct yet
        int step = plan.first_step;
        CHECK(launch_jump(corrector, jump_weights(step, plan.jumps[0], sample_steps, dt)));
        for (size_t k = 0; k < plan.jumps.size(); k++) {
            const int jump = plan.jumps[k], next_jump = k + 1 < plan.jumps.size() ? plan.jumps[k + 1] : 0;
            SamplePredictor predictor;
            RemainderModel(sample_steps, step, dt).weights_at(step + jump, pow(1 - 0.05 * dt, 3 * jump), weights);
            for (int s = 0; s < kSamples; s++) predictor.weights[s] = static_cast<float>(weights[s]);
            CHECK(add_sample(field_.data, dt, jump, predictor));
            if (k == 0) {
                CHECK(read_max_residual(max_residual));
                if (!(max_residual <= kMaxSpectralResidual)) return 0;
            }
            std::copy_backward(sample_steps, sample_steps + kSamples - 1, sample_steps + kSamples);
            sample_steps[0] = step + jump;
            corrector = jump_weights(step, jump, sample_steps, dt);
            step += jump;
            CHECK(launch_jump(corrector, jump_weights(step, next_jump, sample_steps, dt)));    // a jump of 0 steps ends here
        }
        return read_max_residual(max_residual);
    }

    float *result() { return field_.data; }

private:
    struct Transforms { int H, W; cufftHandle forward, inverse; };

    int add_sample(const float *field, double dt, int covered_steps, const SamplePredictor &predictor) {
        const size_t cells = static_cast<size_t>(current_.H) * current_.W;
        SampleSet<float> earlier;
        for (int s = 0; s < kSamples; s++) earlier.data[s] = remainders_[(newest_ + s) % kSlots].data;
        newest_ = (newest_ + kSlots - 1) % kSlots;
        const int blocks = static_cast<int>((cells + 16 * kBlockSize - 1) / (16 * kBlockSize));
        sample_remainder<<<blocks, kBlockSize, 0, stream_>>>(field, remainders_[newest_].data, earlier, predictor, cells,
                                                             static_cast<float>(dt), static_cast<float>(covered_steps),
                                                             max_residual_.data);
        CHECK(cufftExecR2C(current_.forward, remainders_[newest_].data, spectra_[newest_].data));
        return 0;
    }

    int launch_jump(const JumpWeights &corrector, const JumpWeights &predictor) {
        SampleSet<cufftComplex> samples;
        for (int s = 0; s < kSamples; s++) samples.data[s] = spectra_[(newest_ + s) % kSlots].data;
        const int H = current_.H, W = current_.W;
        jump_modes<<<blocks_for(static_cast<size_t>(H) * (W / 2 + 1)), kBlockSize, 0, stream_>>>(
            state_.data, predicted_.data, samples, H, W, corrector, predictor);
        CHECK(cufftExecC2R(current_.inverse, predicted_.data, field_.data));
        return 0;
    }

    int read_max_residual(float &value) {                        // stored as the bits of a float
        CHECK(cudaMemcpyAsync(&value, max_residual_.data, sizeof(value), cudaMemcpyDeviceToHost, stream_));
        CHECK(cudaStreamSynchronize(stream_));
        return 0;
    }

    static constexpr int kSlots = kSamples + 1;                  // one more, so a new sample can be compared
    std::vector<Transforms> transforms_;                         // one entry per grid size
    Transforms current_ = {};
    DeviceBuffer<float> remainders_[kSlots], field_;
    DeviceBuffer<cufftComplex> spectra_[kSlots], state_, predicted_;
    DeviceBuffer<int> max_residual_;
    int newest_ = 0;
    cudaStream_t stream_ = nullptr;
};
