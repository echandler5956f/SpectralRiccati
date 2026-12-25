#include "../flight/simulation/lockstep_flight.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

namespace flight
{
    namespace
    {
        class HoverPolicy final : public Policy
        {
        public:
            HoverPolicy(double measured_at, const Vehicle &vehicle)
                : Policy(measured_at), thrust_(vehicle.mass * vehicle.gravity_world.norm())
            {
            }
            Control command(double, const Measurement &) const override { return {thrust_, 0.0, 0.0, 0.0}; }

        private:
            double thrust_;
        };

        class HoverController final : public Controller
        {
        public:
            std::shared_ptr<const Policy> plan(const Measurement &measurement, const Reference &) override
            {
                return std::make_shared<HoverPolicy>(measurement.time, Vehicle{});
            }
        };

        std::vector<PlanRecord> plansOf(double plan_period, double solve_time)
        {
            HoverController controller;
            Timing timing;
            timing.plan_period = plan_period;
            LockstepSettings settings;
            settings.duration = 0.1;
            settings.solve_time = solve_time;
            return flyLockstep(controller, Vehicle{}, paperCurve(), timing, settings).plans;
        }

        double period(const std::vector<PlanRecord> &plans)
        {
            return (plans.back().measured_at - plans[1].measured_at) / static_cast<double>(plans.size() - 2);
        }
    } // namespace

    TEST(LockstepFlight, PlansEveryPeriodWhenSolvesAreShorter)
    {
        const auto plans = plansOf(2e-3, 0.5e-3);
        EXPECT_EQ(plans.size(), 50u);
        EXPECT_NEAR(period(plans), 2e-3, 1e-9);
    }

    TEST(LockstepFlight, PlansAsSoonAsALongSolveReturns)
    {
        EXPECT_NEAR(period(plansOf(2e-3, 3.45e-3)), 3.5e-3, 1e-9);
        EXPECT_NEAR(period(plansOf(2e-3, 3.5e-3)), 3.5e-3, 1e-9);
    }

    TEST(LockstepFlight, MeasuresAtTheOffsetIntoEveryPeriod)
    {
        HoverController controller;
        Timing timing;
        timing.measurement_offset = 0.7e-4;
        LockstepSettings settings;
        settings.duration = 0.1;
        const auto flight = flyLockstep(controller, Vehicle{}, paperCurve(), timing, settings);
        const double start = flight.plans.front().measured_at;
        for (std::size_t tick = 0; tick < flight.samples.size(); ++tick)
            EXPECT_NEAR(flight.samples[tick].time - start, 1e-4 * static_cast<double>(tick) + 0.7e-4, 1e-9);
    }

    TEST(LockstepFlight, HoldsTheVehicleAtHover)
    {
        HoverController controller;
        LockstepSettings settings;
        settings.duration = 0.1;
        const auto flight = flyLockstep(controller, Vehicle{}, paperCurve(), Timing{}, settings);
        ASSERT_EQ(flight.samples.size(), 1000u);
        EXPECT_LE((flight.samples.back().state.head<3>() - paperCurve().offset).norm(), 1e-12);
    }
} // namespace flight
