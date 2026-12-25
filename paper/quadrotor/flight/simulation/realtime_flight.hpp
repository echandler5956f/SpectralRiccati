#pragma once

#include "../control/controller.hpp"
#include "../problem.hpp"
#include "../scoring/flight_record.hpp"

#include <optional>

namespace flight
{
    struct RealtimeSettings
    {
        double duration = 0.0;
        std::optional<int> vehicle_cpu;
        std::optional<int> controller_cpu;
    };

    FlightRecord flyRealtime(Controller &controller, const Vehicle &vehicle, const CurveSettings &curve,
                             const Timing &timing, const RealtimeSettings &settings);
} // namespace flight
