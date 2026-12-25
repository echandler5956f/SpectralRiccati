#include "../../applications/quadrotor/controller/fourier_window.hpp"
#include "../../applications/quadrotor/controller/rti_control.hpp"
#include "../../applications/quadrotor/reference/catalog.hpp"
#include "../../applications/quadrotor/scorecard/flight.hpp"

#include <gtest/gtest.h>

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

        std::unique_ptr<RtiControl> makeController(const Constants &c, int stages, const FourierWindow &window)
        {
            return makeRtiController(2, 16, ChainForm::Resolvent, c, flightSettings(stages), window);
        }

        void flyTick(const Constants &c, const FeedbackPolicy &policy, double t0, std::array<double, StateSize> &x)
        {
            const long command_steps = std::lround(kCommandPeriod / kPlantStep);
            for (long q = 0; q < kCommandsPerTick; ++q)
            {
                const double from = t0 + q * kCommandPeriod;
                const std::array<double, ControlSize> u =
                    saturate(c, policy.command(from, from + kCommandPeriod, from, x));
                for (long k = 0; k < command_steps; ++k) x = plantStep(c, x, u);
            }
        }
    } // namespace

    TEST(RtiPoseSign, CommandsIgnoreTheMeasuredSign)
    {
        const Constants c = paperConstants();
        FourierWindow window;
        window.set(loop());
        const std::unique_ptr<RtiControl> plant_sign = makeController(c, 14, window),
                                          alternating = makeController(c, 14, window);
        plant_sign->start();
        alternating->start();
        std::array<double, StateSize> x = referenceState(c, 0.0);
        const long ticks = std::lround(1.2 * loop().period / kTick);
        for (long tick = 0; tick < ticks; ++tick)
        {
            std::array<double, StateSize> negated = x;
            for (int e = 0; e < PoseSize; ++e) negated[e] = -negated[e];
            const double t0 = tick * kTick;
            const FeedbackPolicy policy = plant_sign->tick(t0, x).policy;
            const FeedbackPolicy other = alternating->tick(t0, tick % 2 ? negated : x).policy;
            for (long q = 0; q < kCommandsPerTick; ++q)
            {
                const double from = t0 + q * kCommandPeriod, to = from + kCommandPeriod;
                for (const std::array<double, StateSize> &measured : {x, negated})
                {
                    const std::array<double, ControlSize> u = policy.command(from, to, from, measured),
                                                          v = other.command(from, to, from, x);
                    for (int k = 0; k < ControlSize; ++k) ASSERT_EQ(u[k], v[k]) << "tick " << tick << " command " << q;
                }
            }
            flyTick(c, policy, t0, x);
        }
    }

    TEST(RtiPoseSign, TracksThroughReferenceSignFlips)
    {
        constexpr double kTrackingBound = 1e-6;
        const Constants c = paperConstants();
        FourierWindow window;
        window.set(loop());
        const std::unique_ptr<RtiControl> controller = makeController(c, 240, window);
        controller->start();
        std::array<double, StateSize> x = referenceState(c, 0.0);
        const long ticks = std::lround(2.0 * loop().period / kTick);
        for (long tick = 0; tick < ticks; ++tick)
        {
            flyTick(c, controller->tick(tick * kTick, x).policy, tick * kTick, x);
            double p[3], p_reference[3];
            decodePosition(x.data() + Qd, x.data() + Qr, p);
            loop().position((tick + 1) * kTick, p_reference);
            const double error = std::hypot(p[0] - p_reference[0], p[1] - p_reference[1], p[2] - p_reference[2]);
            ASSERT_LT(error, kTrackingBound) << "tick " << tick;
        }
    }
} // namespace sre::quadrotor
