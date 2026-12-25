#pragma once

#include "reference/fourier_curve.hpp"

#include <numbers>

namespace flight
{
    struct TrackingWeights
    {
        double position = 250.0;
        double attitude = 5.0;
        double velocity = 2.5;
        double body_rate = 5.0;
        double thrust = 1.0;
        double moment = 500.0;
    };

    struct Timing
    {
        double horizon = 1.0;
        double plan_period = 1e-3;
        double command_period = 1e-4;
        double integration_step = 5e-5;
        double plan_lifetime = 0.05;
        // Hardware estimator and actuator clocks are not phase-locked, and this sub-period sampling offset becomes
        // observable once closed-loop tracking reaches nanometer precision.
        double measurement_offset = 0.0;
    };

    // Section VIII-B tracks the 3 s Lissajous curve (-4 cos(phi), 0.8 sin(2 phi), 1.5 + 0.5 sin(phi)) m at phase
    // phi = 2 pi t / 3. A 4 s smoothstep ramp enters the loop from hover at (-4, 0, 1.5) m.
    inline CurveSettings paperCurve()
    {
        constexpr double kQuarterTurn = -std::numbers::pi / 2.0;
        CurveSettings curve;
        curve.axes = {{{{4.0, 0, 0.0}, {-4.0, 1, 0.0}}, {{0.8, 2, kQuarterTurn}}, {{0.5, 1, kQuarterTurn}}}};
        curve.offset = {-4.0, 0.0, 1.5};
        curve.period = 3.0;
        curve.ramp = 4.0;
        return curve;
    }
} // namespace flight
