#pragma once

#include "controller_kernels.cuh"
#include "rti_controller.cuh"
#include "rti_settings.hpp"

#include "../model/quadrotor_problem.cuh"

#include "sre/chain/chain_steps.cuh"
#include "sre/gains/chart_queries.cuh"
#include "sre/runtime/batch_storage.hpp"
#include "sre/sqp/newton_sqp.cuh"

#include <stdexcept>
#include <vector>

namespace sre::quadrotor
{
    inline constexpr int GainSize = ControlSize * StateSize;
    inline constexpr int PlanFields = StateSize + ControlSize;
    inline constexpr int KrylovAccount = 2;
    static_assert(kHistoryKrylovConverged == kHistoryKrylov + 1);

    template <int Rho, int Depth, class Step>
    RtiController<Rho, Depth, Step>::RtiController(const Constants &constants, const ControllerSettings &settings,
                                                   const WindowReference &reference)
        : settings_(settings), stages_(settings.stages), reference_(reference), rule_(settings.stages),
          transform_(makeLegendreTransform(rule_, Rho)), transform_workspace_(transform_->get_workspace_bytes()),
          constants_(1), recurrence_(std::size_t(RecurrenceStride) * stages_),
          shifted_basis_(std::size_t(stages_) * stages_), reference_states_(std::size_t(StateSize) * stages_),
          reference_controls_(std::size_t(ControlSize) * stages_), boundary_(StateSize), tick_times_(1),
          plan_rate_modes_(std::size_t(StateSize) * stages_), plan_control_modes_(std::size_t(ControlSize) * stages_),
          has_plan_(1), plan_sign_(1), plan_time_(1), plan_pose_(4)
    {
        if (stages_ > kPoseSignThreads * kPoseSignRun)
            throw std::invalid_argument("more stages than the pose-sign kernel's block holds");
        recurrence_.upload(legendreRecurrence(stages_));
        const NodeGeometry geometry{stages_, rule_.get_nodes(), rule_.get_complements(), rule_.get_weights(),
                                    rule_.get_view_widths()};
        gains_ = std::make_unique<ChartQueries<StateSize, ControlSize>>(geometry, *transform_, gainTimes(settings));

        SRE_CUDA(cudaMemcpy(constants_.data(), &constants, sizeof(Constants), cudaMemcpyHostToDevice));
        const QuadrotorTracking::Data data{constants_.data(), reference_states_.data(), reference_controls_.data(),
                                           boundary_.data(), stages_};
        sqp_ = std::make_unique<Sqp>(geometry, *transform_, 1, rtiSettings(settings), data);
        upload(sqp_->get_storage().horizons, std::vector<double>{settings.horizon});
        start();
        SRE_CUDA(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        SRE_CUDA(cudaMallocHost(&pinned_input_, (1 + StateSize) * sizeof(double)));
        SRE_CUDA(cudaMallocHost(&pinned_output_, (StateSize + std::size_t(PlanFields) * stages_ +
                                                  std::size_t(settings.gain_samples) * GainSize + KrylovAccount) *
                                                     sizeof(double)));
    }

    template <int Rho, int Depth, class Step>
    void RtiController<Rho, Depth, Step>::record(cudaStream_t stream)
    {
        const SqpArrays<StateSize, ControlSize, double> &st = sqp_->get_storage();
        const int s = stages_;
        SRE_CUDA(cudaMemcpyAsync(tick_times_.data(), pinned_input_, sizeof(double), cudaMemcpyHostToDevice, stream));
        SRE_CUDA(cudaMemcpyAsync(st.initial_states.data, pinned_input_ + 1, StateSize * sizeof(double),
                                 cudaMemcpyHostToDevice, stream));
        reference_.record({s, constants_.data(), rule_.get_nodes(), st.horizons, tick_times_.data(),
                           reference_states_.data(), reference_controls_.data(), boundary_.data()},
                          stream);
        poseSignKernel<<<1, kPoseSignThreads, 0, stream>>>(s, has_plan_.data(), plan_pose_.data(),
                                                           reference_states_.data(), boundary_.data(),
                                                           st.initial_states.data, plan_sign_.data());
        shiftedBasisKernel<<<warpBlocksFor(s), kWarpThreads, 0, stream>>>(
            s, rule_.get_nodes(), st.horizons, tick_times_.data(), has_plan_.data(), plan_time_.data(),
            recurrence_.data(), shifted_basis_.data());
        warmStartKernel<<<blocksFor(long(s) * PlanFields), kThreadsPerBlock, 0, stream>>>(
            constants_.data(), s, rule_.get_nodes(), st.horizons, tick_times_.data(), has_plan_.data(),
            plan_time_.data(), plan_sign_.data(), shifted_basis_.data(), plan_rate_modes_.data(),
            plan_control_modes_.data(), reference_states_.data(), reference_controls_.data(), st.rates.data,
            st.controls.data);
        sqp_->record(stream);
        transform_->analyze(st.rates.data, plan_rate_modes_.data(), {StateSize}, transform_workspace_.data(), stream);
        transform_->analyze(st.controls.data, plan_control_modes_.data(), {ControlSize}, transform_workspace_.data(),
                            stream);
        markPlannedKernel<<<1, 1, 0, stream>>>(tick_times_.data(), st.initial_states.data, has_plan_.data(),
                                               plan_time_.data(), plan_pose_.data());
        gains_->evaluate(sqp_->get_chart(), stream);
        double *out = pinned_output_;
        SRE_CUDA(
            cudaMemcpyAsync(out, st.initial_states.data, StateSize * sizeof(double), cudaMemcpyDeviceToHost, stream));
        out += StateSize;
        SRE_CUDA(cudaMemcpyAsync(out, plan_rate_modes_.data(), plan_rate_modes_.size() * sizeof(double),
                                 cudaMemcpyDeviceToHost, stream));
        out += plan_rate_modes_.size();
        SRE_CUDA(cudaMemcpyAsync(out, plan_control_modes_.data(), plan_control_modes_.size() * sizeof(double),
                                 cudaMemcpyDeviceToHost, stream));
        out += plan_control_modes_.size();
        SRE_CUDA(cudaMemcpyAsync(out, gains_->get_gains().data(), gains_->get_gains().size() * sizeof(double),
                                 cudaMemcpyDeviceToHost, stream));
        out += gains_->get_gains().size();
        SRE_CUDA(cudaMemcpyAsync(out, sqp_->get_results().history + kHistoryKrylov, KrylovAccount * sizeof(double),
                                 cudaMemcpyDeviceToHost, stream));
    }

    template <int Rho, int Depth, class Step>
    void RtiController<Rho, Depth, Step>::start()
    {
        SRE_CUDA(cudaMemset(has_plan_.data(), 0, sizeof(int)));
    }

    template <int Rho, int Depth, class Step>
    RtiTick RtiController<Rho, Depth, Step>::tick(double t0, const std::array<double, StateSize> &x0)
    {
        pinned_input_[0] = t0;
        for (int c = 0; c < StateSize; ++c) pinned_input_[1 + c] = x0[c];
        if (!graph_) graph_ = std::make_unique<CapturedGraph>(stream_, [&](cudaStream_t s) { record(s); });
        graph_->launch(stream_);
        SRE_CUDA(cudaStreamSynchronize(stream_));
        const double *initial_state = pinned_output_, *rate_modes = initial_state + StateSize,
                     *control_modes = rate_modes + std::size_t(StateSize) * stages_,
                     *gains = control_modes + std::size_t(ControlSize) * stages_,
                     *krylov = gains + std::size_t(settings_.gain_samples) * GainSize;
        return {{{t0, settings_.horizon, stages_, initial_state, rate_modes, control_modes},
                 {t0, settings_.gain_spacing, settings_.gain_samples, gains}},
                int(krylov[0]),
                krylov[1] != 0.0};
    }

    template <int Rho, int Depth, class Step>
    RtiController<Rho, Depth, Step>::~RtiController()
    {
        cudaFreeHost(pinned_output_);
        cudaFreeHost(pinned_input_);
        cudaStreamDestroy(stream_);
    }
} // namespace sre::quadrotor
