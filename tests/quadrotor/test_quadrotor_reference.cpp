#include "../../applications/quadrotor/model/tracking_cost.cuh"
#include "../../applications/quadrotor/reference/catalog.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace sre::quadrotor
{
    namespace
    {
        constexpr double kStep = 1e-5;
        constexpr double kConsistency = 1e-7;
        constexpr double kPi = 3.14159265358979323846;
    } // namespace

    TEST(QuadrotorReference, SatisfiesTheDynamics)
    {
        const Constants c = paperConstants();
        for (const CatalogProblem &problem : scorecardProblems())
            for (double phase : {0.0, 0.12, 0.37, 0.5, 0.73, 0.96})
            {
                const double t = phase * problem.reference.period;
                double x[StateSize], u[ControlSize], ahead[StateSize], behind[StateSize], scratch[ControlSize],
                    rate[StateSize];
                problem.reference.reference(c, t, x, u);
                problem.reference.reference(c, t + kStep, ahead, scratch);
                problem.reference.reference(c, t - kStep, behind, scratch);
                for (double *neighbour : {ahead, behind})
                    if (oppositePoses(neighbour + Qr, x + Qr))
                        for (int e = 0; e < PoseSize; ++e) neighbour[e] = -neighbour[e];
                dynamics(c, x, u, rate);
                for (int e = 0; e < StateSize; ++e)
                    EXPECT_NEAR(rate[e], (ahead[e] - behind[e]) / (2 * kStep), kConsistency * (1 + std::fabs(rate[e])))
                        << problem.name << " t " << t << " entry " << e;
            }
    }

    TEST(QuadrotorReference, ResidualVanishesOnTheReference)
    {
        const Constants c = paperConstants();
        for (const CatalogProblem &problem : scorecardProblems())
        {
            double x[StateSize], u[ControlSize], residual[StateSize];
            problem.reference.reference(c, 0.43 * problem.reference.period, x, u);
            stateResidual(x, x, residual);
            for (double r : residual) EXPECT_NEAR(r, 0.0, 1e-14) << problem.name;
        }
    }

    TEST(QuadrotorReference, CatalogMatchesClosedForms)
    {
        const auto problems = scorecardProblems();
        const double t = 0.77;
        double p[3];
        const double w = 2 * kPi / 3.0;
        problems[0].reference.position(t, p);
        EXPECT_NEAR(p[0], -4 * std::cos(w * t), 1e-14);
        EXPECT_NEAR(p[1], 0.8 * std::sin(2 * w * t), 1e-14);
        EXPECT_NEAR(p[2], 1.5 + 0.5 * std::sin(w * t), 1e-14);
        const double loop = 2 * kPi / 0.875;
        problems[1].reference.position(t, p);
        EXPECT_NEAR(p[0], -4 + std::cos(loop * t), 1e-14);
        EXPECT_NEAR(p[1], 0.0, 1e-14);
        EXPECT_NEAR(p[2], 1.5 + std::sin(loop * t), 1e-14);
        const FlatOutput clover = problems[2].reference.flatOutput(0.25 * problems[2].reference.period);
        EXPECT_NEAR(clover.yaw.v, kPi, 1e-14);
        EXPECT_NEAR(clover.yaw.d1, 4 * kPi / 5.75, 1e-14);
    }
} // namespace sre::quadrotor
