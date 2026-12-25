#include "lockstep_flight.hpp"

#include "../control/command_source.hpp"
#include "simulator.hpp"
#include "timed_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace flight
{
    namespace
    {
        long solveTicks(double solve_time, double period)
        {
            constexpr double kRounding = 1e-6;
            return std::lround(std::ceil(solve_time / period - kRounding));
        }
    } // namespace

    FlightRecord flyLockstep(Controller &controller, const Vehicle &vehicle, const CurveSettings &curve,
                             const Timing &timing, const LockstepSettings &settings)
    {
        // Offsetting the simulated epoch away from zero matches the floating-point timestamp precision of steady-clock
        // real-time flights.
        constexpr double kStartTime = 1000.0;
        const double period = timing.command_period;
        const long ticks = std::lround(settings.duration / period);
        const long ticks_per_solve = solveTicks(settings.solve_time, period);
        const long ticks_per_plan = std::max(std::lround(timing.plan_period / period), ticks_per_solve);

        const Reference reference(vehicle, curve, kStartTime);
        CommandSource commands(vehicle, timing.plan_lifetime);
        Simulator simulator(vehicle, timing.integration_step, curve.offset);

        FlightRecord flight;
        flight.samples.reserve(ticks);
        flight.plans.reserve(ticks / ticks_per_plan + 1);
        std::vector<Measurement> measurements{{kStartTime, simulator.get_state()}};
        measurements.reserve(ticks + 1);
        for (long tick = 0; tick < ticks; ++tick)
        {
            const double time = kStartTime + static_cast<double>(tick) * period;
            if (tick % ticks_per_plan == 0)
            {
                const std::size_t latest = measurements.size() - 1;
                const std::size_t age = std::min(latest, static_cast<std::size_t>(ticks_per_solve));
                if (auto policy = planTimed(controller, measurements[latest - age], reference, flight.plans))
                    commands.replace(std::move(policy));
            }
            const auto control = commands.at(time, measurements.back());
            if (!control) throw std::runtime_error("no plan covers " + std::to_string(time - kStartTime) + " s");

            const Measurement measurement = simulator.flyPeriod(*control, time, timing);
            measurements.push_back(measurement);
            flight.samples.push_back({measurement.time, *control, measurement.state, reference.at(measurement.time)});
        }
        return flight;
    }
} // namespace flight
