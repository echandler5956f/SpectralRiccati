#pragma once

#include "../flight/control/controller.hpp"
#include "../flight/problem.hpp"

#include "quadrotor/controller/rti_control.hpp"
#include "quadrotor/controller/sampled_window.hpp"

#include <memory>
#include <optional>

namespace sre_mpc
{
    // Section VIII-B runs one Gauss-Newton SQP step of Algorithm 3 per replan on a single global Gauss-Legendre
    // polynomial across the 1 s horizon, preconditioned by the Spectral Riccati lattice of Algorithm 2. Between
    // replans the 10 kHz actuator loop evaluates the spectral feedback policy (38) through the rational HJB gain
    // chart (49).
    class SreController final : public flight::Controller
    {
    public:
        SreController(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights,
                      const flight::Timing &timing, int stages);

        std::shared_ptr<const flight::Policy> plan(const flight::Measurement &measurement,
                                                   const flight::Reference &reference) override;
        std::optional<int> get_krylov_steps() const override { return krylov_steps_; }

    private:
        // One dummy hover replan during construction loads CUDA kernels and captures the solver graph before timed
        // flight begins.
        void warmUp(const flight::Vehicle &vehicle);

        double horizon_;
        double command_period_;
        sre::quadrotor::SampledWindow window_;
        std::unique_ptr<sre::quadrotor::RtiControl> solver_;
        std::optional<int> krylov_steps_;
    };
} // namespace sre_mpc
