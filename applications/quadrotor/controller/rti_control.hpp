#pragma once

#include "feedback_policy.hpp"

#include <array>
#include <memory>

namespace sre::quadrotor
{
    struct ControllerSettings
    {
        int stages = 240;
        double horizon = 1.0;
        int gain_samples = 0;
        double gain_spacing = 0.0;
        double krylov_tolerance = 4e-4;
        int krylov_max_iterations = 64;
    };

    // Local degree sweeps use either the 2n x 2n symplectic resolvent step (26) or the n x n Riccati-Kalman step (22).
    enum class ChainForm
    {
        Resolvent,
        RiccatiKalman,
    };

    struct RtiTick
    {
        FeedbackPolicy policy;
        int krylov_steps;
        bool krylov_converged;
    };

    class RtiControl
    {
    public:
        virtual ~RtiControl() = default;

        virtual void start() = 0;
        virtual RtiTick tick(double t0, const std::array<double, StateSize> &x0) = 0;
    };

    class WindowReference;

    std::unique_ptr<RtiControl> makeRtiController(int rho, int depth, ChainForm form, const Constants &constants,
                                                  const ControllerSettings &settings, const WindowReference &reference);
} // namespace sre::quadrotor
