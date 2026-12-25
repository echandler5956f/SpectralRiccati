#pragma once

#include "../control/controller.hpp"
#include "../problem.hpp"
#include "../scoring/flight_record.hpp"

namespace flight
{
    // Lock-step mode pauses plant integration during each solve and delays plan activation by solve_time seconds of
    // simulated flight so closed-loop errors stay independent of host speed.
    struct LockstepSettings
    {
        double duration = 0.0;
        double solve_time = 0.0;
    };

    FlightRecord flyLockstep(Controller &controller, const Vehicle &vehicle, const CurveSettings &curve,
                             const Timing &timing, const LockstepSettings &settings);
} // namespace flight
