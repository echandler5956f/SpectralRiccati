#include "fly.hpp"

#include "../scoring/solve_summary.hpp"
#include "../scoring/trace.hpp"
#include "../scoring/tracking_error.hpp"
#include "../simulation/lockstep_flight.hpp"
#include "../simulation/realtime_flight.hpp"
#include "options.hpp"

#include <cstdio>
#include <exception>

namespace flight
{
    namespace
    {
        FlightRecord flyClock(Controller &controller, const Vehicle &vehicle, const CurveSettings &curve,
                              const Options &options)
        {
            const double duration = curve.ramp + (options.warm_up_cycles + options.scored_cycles) * curve.period;
            if (options.clock == Clock::Realtime)
                return flyRealtime(controller, vehicle, curve, options.timing,
                                   {duration, options.vehicle_cpu, options.controller_cpu});
            return flyLockstep(controller, vehicle, curve, options.timing, {duration, options.solve_time});
        }

        void report(const TrackingError &error, const SolveSummary &solves)
        {
            std::printf("position %.4g m  attitude %.4g rad  velocity %.4g m/s  body rate %.4g rad/s  "
                        "(rms of %zu samples; largest position error %.4g m)\n",
                        error.position, error.attitude, error.velocity, error.body_rate, error.samples,
                        error.max_position);
            std::printf("solve time %.3f ms median  %.3f ms p99  (%zu plans)\n", solves.median_ms, solves.p99_ms,
                        solves.plans);
            if (solves.krylov)
                std::printf("Krylov steps %g median  (none in %.1f%% of the plans)\n", solves.krylov->median_steps,
                            100.0 * solves.krylov->zero_share);
        }
    } // namespace

    int fly(int argc, char **argv, const ControllerFactory &factory)
    try
    {
        const Options options = parseOptions(argc, argv);
        const Vehicle vehicle;
        const CurveSettings curve = paperCurve();
        const auto controller = factory(vehicle, TrackingWeights{}, options.timing, options.resolution);
        const FlightRecord flight = flyClock(*controller, vehicle, curve, options);
        const double scored_from = flight.samples.back().time - options.scored_cycles * curve.period;
        report(trackingError(flight.samples, scored_from), solveSummary(flight.plans, scored_from));
        if (options.trace) writeTrace(*options.trace, flight.samples);
        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
} // namespace flight
