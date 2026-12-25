#pragma once

#include "flight_record.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace flight
{
    struct SolveSummary
    {
        struct Krylov
        {
            double median_steps = 0.0;
            double zero_share = 0.0;
        };

        std::size_t plans = 0;
        double median_ms = 0.0;
        double p99_ms = 0.0;
        std::optional<Krylov> krylov;
    };

    SolveSummary solveSummary(const std::vector<PlanRecord> &plans, double scored_from);
} // namespace flight
