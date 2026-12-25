#pragma once

#include "rti_control.hpp"
#include "window_reference.hpp"

#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/legendre/legendre_transform.hpp"
#include "sre/runtime/captured_graph.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <array>
#include <memory>

namespace sre
{
    template <class P, int Rho, int Depth, class Step, class LatticeReal, class K, bool Batched>
    class NewtonSqp;
    template <int N, int M>
    class ChartQueries;
} // namespace sre

namespace sre::quadrotor
{
    struct QuadrotorTracking;

    // RtiController runs the real-time iteration scheme of Section VIII-B as a single captured CUDA graph. Each tick
    // performs one full-step Gauss-Newton SQP update and tabulates the rational HJB gains (49) into pinned memory.
    template <int Rho, int Depth, class Step>
    class RtiController final : public RtiControl
    {
    public:
        // An FP32 lattice preconditioner inside an FP64 outer SQP step reaches ~2e-7 single-sweep residual, well below
        // the 4e-4 RTI Krylov tolerance.
        using Sqp = NewtonSqp<QuadrotorTracking, Rho, Depth, Step, float, double, false>;

        RtiController(const Constants &constants, const ControllerSettings &settings, const WindowReference &reference);
        ~RtiController() override;

        void start() override;
        RtiTick tick(double t0, const std::array<double, StateSize> &x0) override;
        cudaStream_t get_stream() const { return stream_; }

    private:
        void record(cudaStream_t stream);

        ControllerSettings settings_;
        int stages_;
        const WindowReference &reference_;
        GaussLegendreRule rule_;
        std::unique_ptr<LegendreTransform> transform_;
        DeviceBuffer<char> transform_workspace_;
        DeviceBuffer<Constants> constants_;
        DeviceBuffer<double> recurrence_, shifted_basis_;
        DeviceBuffer<double> reference_states_, reference_controls_, boundary_, tick_times_, plan_rate_modes_,
            plan_control_modes_;
        DeviceBuffer<int> has_plan_, plan_sign_;
        DeviceBuffer<double> plan_time_, plan_pose_;
        std::unique_ptr<Sqp> sqp_;
        std::unique_ptr<ChartQueries<StateSize, ControlSize>> gains_;
        cudaStream_t stream_;
        std::unique_ptr<CapturedGraph> graph_;
        double *pinned_input_ = nullptr;
        double *pinned_output_ = nullptr;
    };
} // namespace sre::quadrotor
