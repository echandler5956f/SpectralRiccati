#include "quadrotor/cpu/cpu_rti_factory.hpp"
#include "quadrotor/cpu/host_window.hpp"
#include "quadrotor/reference/catalog.hpp"
#include "quadrotor/scorecard/flight.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <memory>

namespace sre::quadrotor
{
    namespace
    {
        const FourierReference &loop()
        {
            static const FourierReference reference = scorecardProblems()[1].reference;
            return reference;
        }

        std::array<double, StateSize> referenceState(const Constants &c, double t)
        {
            std::array<double, StateSize> x;
            double u[ControlSize];
            loop().reference(c, t, x.data(), u);
            return x;
        }

        double trackingError(int stages, int threads)
        {
            const Constants c = paperConstants();
            HostFourierWindow window;
            const std::unique_ptr<RtiControl> controller =
                makeCpuRtiController(2, 16, c, flightSettings(stages), window, threads);
            const FlightRecord flight = fly(*controller, window, c, loop(), 0.0, referenceState(c, 0.0));
            return std::sqrt(flight.squared_error / flight.samples);
        }
    } // namespace

    TEST(CpuRti, TracksTheReference)
    {
        constexpr double kTrackingBound = 1e-6;
        EXPECT_LT(trackingError(48, 4), kTrackingBound);
    }

    TEST(CpuRti, ThreadsKeepEveryDigit) { EXPECT_EQ(trackingError(16, 1), trackingError(16, 4)); }

    TEST(CpuRti, CommandsIgnoreTheMeasuredSign)
    {
        const Constants c = paperConstants();
        HostFourierWindow window;
        window.set(loop());
        const auto controller = [&] { return makeCpuRtiController(2, 16, c, flightSettings(16), window, 1); };
        const std::unique_ptr<RtiControl> plain = controller(), alternating = controller();
        for (int tick = 0; tick < 200; ++tick)
        {
            const double t0 = tick * kTick, to = t0 + kCommandPeriod;
            const std::array<double, StateSize> x = referenceState(c, t0);
            std::array<double, StateSize> negated = x;
            for (int e = 0; e < PoseSize; ++e) negated[e] = -negated[e];
            const FeedbackPolicy policy = plain->tick(t0, x).policy,
                                 other = alternating->tick(t0, tick % 2 ? negated : x).policy;
            ASSERT_EQ(policy.command(t0, to, t0, x), other.command(t0, to, t0, negated)) << "tick " << tick;
        }
    }
} // namespace sre::quadrotor
