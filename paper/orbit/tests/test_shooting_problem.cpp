#include "common_problem.hpp"

#include "../reference/transfer.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace orbit_problem
{
    TEST(ShootingProblem, HoldsTheCommonDynamicsAndCost)
    {
        Cases cases;
        const shooting::Transfer<double> transfer;
        EXPECT_EQ(transfer.horizon, kHorizon);
        for (int i = 0; i < Cases::kCount; ++i)
        {
            const State x = cases.state();
            const double u = cases.steering();
            // This costate pair makes Pontryagin's minimum principle select the prescribed steering angle u.
            const double length = 1e-6;
            const double pv = -length * std::sin(u) / kThrust;
            const double pt = (0.1 / kHorizon - length * std::cos(u)) / kThrust;
            shooting::Transfer<double>::State f;
            transfer({x[0], x[1], x[2], 0.0, pv, pt, 0.0, x[3]}, f, 0.0);
            const State expected = rate(x, u);
            EXPECT_NEAR(f[0], expected[0], 1e-15);
            EXPECT_NEAR(f[1], expected[1], 1e-15);
            EXPECT_NEAR(f[2], expected[2], 1e-15);
            EXPECT_NEAR(f[7], expected[3], 1e-15);
            EXPECT_NEAR(f[6], runningCost(u), 1e-15);
            EXPECT_NEAR(transfer.objective({x[0], x[1], x[2], 0.0, 0.0, 0.0, 0.0, 0.0}), terminalCost(x), 1e-15);
        }
    }
} // namespace orbit_problem
