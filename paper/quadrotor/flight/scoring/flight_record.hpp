#pragma once

#include "../reference/flatness.hpp"
#include "../vehicle/vehicle.hpp"

#include <optional>
#include <vector>

namespace flight
{
    struct FlightSample
    {
        double time = 0.0;
        Control control = Control::Zero();
        State state = State::Zero();
        ReferencePoint reference;
    };

    struct PlanRecord
    {
        double measured_at = 0.0;
        double solve_ms = 0.0;
        std::optional<int> krylov_steps;
    };

    struct FlightRecord
    {
        std::vector<FlightSample> samples;
        std::vector<PlanRecord> plans;
    };
} // namespace flight
