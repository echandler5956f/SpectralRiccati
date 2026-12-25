#pragma once

#include "../control/controller.hpp"
#include "../scoring/flight_record.hpp"

#include <chrono>
#include <memory>
#include <vector>

namespace flight
{
    inline std::shared_ptr<const Policy> planTimed(Controller &controller, const Measurement &measurement,
                                                   const Reference &reference, std::vector<PlanRecord> &plans)
    {
        const auto start = std::chrono::steady_clock::now();
        auto policy = controller.plan(measurement, reference);
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        plans.push_back({measurement.time, elapsed.count(), controller.get_krylov_steps()});
        return policy;
    }
} // namespace flight
