#include "realtime_flight.hpp"

#include "../control/command_source.hpp"
#include "pinned_thread.hpp"
#include "simulator.hpp"
#include "timed_plan.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace flight
{
    namespace
    {
        double now()
        {
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        }

        void waitUntil(double time)
        {
            while (now() < time) std::this_thread::yield();
        }

        class PlanningThread
        {
        public:
            PlanningThread(Controller &controller, const Reference &reference, CommandSource &commands,
                           std::vector<PlanRecord> &plans, double plan_period, std::optional<int> cpu)
                : controller_(controller), reference_(reference), commands_(commands), plans_(plans),
                  plan_period_(plan_period), cpu_(cpu)
            {
            }

            void measure(const Measurement &measurement)
            {
                latest_.store(std::make_shared<const Measurement>(measurement), std::memory_order_release);
            }

            void start(double time)
            {
                thread_ = std::jthread([this, time](std::stop_token stop) { run(stop, time); });
            }

            void finish()
            {
                thread_.request_stop();
                thread_.join();
                if (failure_) std::rethrow_exception(failure_);
            }

        private:
            void run(std::stop_token stop, double start)
            try
            {
                pinThisThread(cpu_);
                for (double next = start; !stop.stop_requested(); next = std::max(next + plan_period_, now()))
                {
                    waitUntil(next);
                    const auto measurement = latest_.load(std::memory_order_acquire);
                    if (auto policy = planTimed(controller_, *measurement, reference_, plans_))
                        commands_.replace(std::move(policy));
                }
            }
            catch (...)
            {
                failure_ = std::current_exception();
            }

            Controller &controller_;
            const Reference &reference_;
            CommandSource &commands_;
            std::vector<PlanRecord> &plans_;
            double plan_period_;
            std::optional<int> cpu_;
            std::atomic<std::shared_ptr<const Measurement>> latest_{nullptr};
            std::exception_ptr failure_;
            std::jthread thread_;
        };
    } // namespace

    FlightRecord flyRealtime(Controller &controller, const Vehicle &vehicle, const CurveSettings &curve,
                             const Timing &timing, const RealtimeSettings &settings)
    {
        const double period = timing.command_period;
        const long ticks = std::lround(settings.duration / period);
        FlightRecord flight;
        flight.samples.reserve(ticks);
        flight.plans.reserve(std::lround(settings.duration / timing.plan_period) + 1);
        Simulator simulator(vehicle, timing.integration_step, curve.offset);
        CommandSource commands(vehicle, timing.plan_lifetime);

        pinThisThread(settings.vehicle_cpu);
        // A 1 s pre-flight margin absorbs cold-start solver setup before the scheduled trajectory epoch begins.
        constexpr double kFirstPlanMargin = 1.0;
        const double start = now() + kFirstPlanMargin;
        const Reference reference(vehicle, curve, start);
        Measurement measurement{start, simulator.get_state()};
        commands.replace(planTimed(controller, measurement, reference, flight.plans));
        PlanningThread planning(controller, reference, commands, flight.plans, timing.plan_period,
                                settings.controller_cpu);
        planning.measure(measurement);
        planning.start(start + timing.plan_period);
        for (long tick = 0; tick < ticks; ++tick)
        {
            const double time = start + static_cast<double>(tick) * period;
            waitUntil(time);
            const auto control = commands.at(time, measurement);
            if (!control)
            {
                planning.finish();
                throw std::runtime_error("no plan covers " + std::to_string(time - start) + " s");
            }
            measurement = simulator.flyPeriod(*control, time, timing);
            flight.samples.push_back({measurement.time, *control, measurement.state, reference.at(measurement.time)});
            waitUntil(measurement.time);
            planning.measure(measurement);
        }
        planning.finish();
        return flight;
    }
} // namespace flight
