#include "../crocoddyl/ocp/tracking_problem.hpp"
#include "common_problem.hpp"

#include <crocoddyl/core/integ-action-base.hpp>

#include <gtest/gtest.h>

#include <memory>

namespace flight
{
    namespace
    {
        constexpr int kIntervals = 20;
        constexpr double kHorizon = 1.0;

        auto continuousModel(const std::shared_ptr<crocoddyl::ActionModelAbstract> &stage)
        {
            return std::dynamic_pointer_cast<crocoddyl::IntegratedActionModelAbstract>(stage)->get_differential();
        }
    } // namespace

    TEST(CrocoddylProblem, HoldsTheCommonVehicleAndCost)
    {
        Cases cases;
        const RigidBody body(cases.vehicle);
        crocoddyl_mpc::TrackingProblem problem(cases.vehicle, cases.weights, kHorizon / kIntervals, kIntervals);
        const double from = cases.time();
        problem.track(cases.reference, from, kHorizon);
        for (int i = 0; i < kIntervals; ++i)
        {
            const ReferencePoint reference = cases.reference.at(from + (i + 0.5) * kHorizon / kIntervals);
            const State state = cases.stateNear(reference);
            const Control control = cases.control();
            const auto model = continuousModel(problem.get_shooting()->get_runningModels()[i]);
            const auto data = model->createData();
            model->calc(data, state, control);

            const State rate = body.derivative(state, control);
            EXPECT_LE((data->xout - rate.tail<6>()).lpNorm<Eigen::Infinity>(),
                      1e-12 * rate.tail<6>().lpNorm<Eigen::Infinity>());
            const double expected =
                trackingCost(cases.weights, state, reference) + effortCost(cases.weights, control, reference);
            EXPECT_NEAR(data->cost, expected, 1e-12 * expected);
        }
    }

    TEST(CrocoddylProblem, HoldsTheCommonTerminalCost)
    {
        Cases cases;
        crocoddyl_mpc::TrackingProblem problem(cases.vehicle, cases.weights, kHorizon / kIntervals, kIntervals);
        const double from = cases.time();
        problem.track(cases.reference, from, kHorizon);
        const ReferencePoint reference = cases.reference.at(from + kHorizon);
        const State state = cases.stateNear(reference);
        const auto model = continuousModel(problem.get_shooting()->get_terminalModel());
        const auto data = model->createData();
        model->calc(data, state, Control::Zero());
        const double expected = trackingCost(cases.weights, state, reference);
        EXPECT_NEAR(data->cost, expected, 1e-12 * expected);
    }
} // namespace flight
