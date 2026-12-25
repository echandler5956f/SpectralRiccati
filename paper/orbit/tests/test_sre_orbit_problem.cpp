#include "common_problem.hpp"

#include "astrodynamics/cold_start.hpp"

#include <gtest/gtest.h>

using sre::Vector;
using sre::astrodynamics::OrbitTransfer;

namespace orbit_problem
{
    namespace
    {
        Vector<double, 4> vector(const State &x)
        {
            Vector<double, 4> y;
            for (int c = 0; c < 4; ++c) y(c, 0) = x[c];
            return y;
        }
    } // namespace

    TEST(SreOrbitProblem, HoldsTheCommonDynamicsAndCost)
    {
        Cases cases;
        const OrbitTransfer::Data data = OrbitTransfer::benchmark();
        EXPECT_EQ(data.horizon, kHorizon);
        for (int i = 0; i < Cases::kCount; ++i)
        {
            const State x = cases.state();
            const double u = cases.steering();
            const Vector<double, 4> f = OrbitTransfer::dynamics(data, vector(x), u);
            const State expected = rate(x, u);
            for (int c = 0; c < 4; ++c) EXPECT_NEAR(f(c, 0), expected[c], 1e-15);
            EXPECT_NEAR(OrbitTransfer::runningCost(data, u), runningCost(u), 1e-20);
            EXPECT_NEAR(OrbitTransfer::terminalCost(data, 0, vector(x)), terminalCost(x), 1e-15);
        }
    }

    TEST(SreOrbitProblem, StartsFromTheCommonOrbit)
    {
        const auto start = sre::astrodynamics::coldStart(OrbitTransfer::benchmark(), {0.5});
        for (int c = 0; c < 4; ++c) EXPECT_EQ(start.initial_state[c], kInitialState[c]);
        EXPECT_EQ(start.controls[0], 0.0);
    }
} // namespace orbit_problem
