#include "../acados/model/quadrotor_ode.hpp"
#include "../acados/model/tracking_residual.hpp"
#include "../flight/shooting/weight_diagonals.hpp"
#include "common_problem.hpp"

#include <gtest/gtest.h>

namespace flight
{
    TEST(AcadosProblem, FliesTheSimulatedVehicle)
    {
        Cases cases;
        const RigidBody body(cases.vehicle);
        for (int i = 0; i < Cases::kCount; ++i)
        {
            const State state = cases.stateNear(cases.reference.at(cases.time()));
            const Control control = cases.control();
            const State expected = body.derivative(state, control);
            const State rate = acados_mpc::stateRate<double>(state, control, cases.vehicle);
            EXPECT_LE((rate - expected).lpNorm<Eigen::Infinity>(), 1e-13 * expected.lpNorm<Eigen::Infinity>());
        }
    }

    TEST(AcadosProblem, MinimizesTheCommonCost)
    {
        Cases cases;
        for (int i = 0; i < Cases::kCount; ++i)
        {
            const ReferencePoint reference = cases.reference.at(cases.time());
            const State state = cases.stateNear(reference);
            const auto residual = acados_mpc::trackingResidual<double>(state, reference.state());
            const double cost = 0.5 * residual.dot(trackingDiagonal(cases.weights).cwiseProduct(residual));
            const double expected = trackingCost(cases.weights, state, reference);
            EXPECT_NEAR(cost, expected, 1e-12 * expected);
        }
    }
} // namespace flight
