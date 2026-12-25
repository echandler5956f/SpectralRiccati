#pragma once

#include "flight_record.hpp"

#include <cstddef>
#include <vector>

namespace flight
{
    struct TrackingError
    {
        double position = 0.0;
        double attitude = 0.0;
        double velocity = 0.0;
        double body_rate = 0.0;
        double max_position = 0.0;
        std::size_t samples = 0;
    };

    TrackingError trackingError(const std::vector<FlightSample> &flight, double scored_from);
} // namespace flight
