#include "common_problem.hpp"

#include "cold_start.hpp"

#include "astrodynamics/cold_start.hpp"

#include <gtest/gtest.h>

#include <vector>

namespace orbit_problem
{
    TEST(CgpopsProblem, HoldsTheCommonDynamicsAndCost)
    {
        Cases cases;
        for (int i = 0; i < Cases::kCount; ++i)
        {
            State x = cases.state();
            double u = cases.steering(), f[4], running, objective, no_running = 0.0;
            orbit::RadiusRate::evaluate(f[0], x.data(), &u);
            orbit::RadialSpeedRate::evaluate(f[1], x.data(), &u);
            orbit::TangentialSpeedRate::evaluate(f[2], x.data(), &u);
            orbit::AngleRate::evaluate(f[3], x.data(), &u);
            orbit::SteeringCost::evaluate(running, x.data(), &u);
            double *final_state = x.data(), *integral = &no_running;
            orbit::Objective::evaluate(objective, &final_state, &integral);
            const State expected = rate(x, u);
            for (int c = 0; c < 4; ++c) EXPECT_NEAR(f[c], expected[c], 1e-15);
            EXPECT_NEAR(running, runningCost(u), 1e-20);
            EXPECT_NEAR(objective, terminalCost(x), 1e-15);
        }
    }

    TEST(CgpopsProblem, StartsFromTheSameTrajectoryAsSre)
    {
        const std::vector<double> nodes = {0.0, 0.1, 0.35, 0.5, 0.8, 1.0};
        const auto start = sre::astrodynamics::coldStart(sre::astrodynamics::OrbitTransfer::benchmark(), nodes);
        orbit::ColdStart cold_start;
        for (std::size_t k = 0; k < nodes.size(); ++k)
        {
            const State expected = rate(cold_start.at(nodes[k] * kHorizon), 0.0);
            for (std::size_t c = 0; c < 4; ++c)
                EXPECT_NEAR(start.rates[c * nodes.size() + k], expected[c], 1e-11) << "node " << k;
        }
    }
} // namespace orbit_problem
