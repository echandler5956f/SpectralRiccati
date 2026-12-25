#include "../../applications/quadrotor/model/quadrotor_problem.cuh"
#include "../../applications/quadrotor/reference/catalog.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace sre::quadrotor
{
    namespace
    {
        constexpr double kStep = 1e-6;
        constexpr double kAgreement = 1e-7;

        struct Node
        {
            Constants constants = paperConstants();
            double reference[StateSize], reference_control[ControlSize], x[StateSize], u[ControlSize];
            QuadrotorTracking::Data data;

            Node()
            {
                scorecardProblems()[0].reference.reference(constants, 0.8, reference, reference_control);
                for (int e = 0; e < StateSize; ++e) x[e] = reference[e] + 0.01 * std::sin(1.0 + e);
                for (int k = 0; k < ControlSize; ++k) u[k] = reference_control[k] + 0.1 * std::cos(2.0 + k);
                data = {&constants, reference, reference_control, reference, 1};
            }
        };

        double cost(const Node &n, const double *x, const double *u)
        {
            Vector<double, StateSize> state;
            Vector<double, ControlSize> control;
            for (int e = 0; e < StateSize; ++e) state.entries[e] = x[e];
            for (int k = 0; k < ControlSize; ++k) control.entries[k] = u[k];
            return QuadrotorTracking::evaluate(n.data, 0, 0, state, control).cost;
        }
    } // namespace

    TEST(QuadrotorLinearization, MatchesCentralDifferences)
    {
        Node n;
        TeamArena<1> arena{nullptr};
        StageWork<StateSize, ControlSize, 1> model(arena);
        QuadrotorTracking::Work<1> work(arena);
        const StageArrays<StateSize, ControlSize> m = model.arrays();
        QuadrotorTracking::linearize(Team<1>{0}, n.data, 0, 0, 0, n.x, n.u, nullptr, m, work);

        double jacobian[StateSize * StateSize];
        for (int d = 0; d < StateSize + ControlSize; ++d)
        {
            double xp[StateSize], xm[StateSize], up[ControlSize], um[ControlSize];
            for (int e = 0; e < StateSize; ++e) xp[e] = xm[e] = n.x[e];
            for (int k = 0; k < ControlSize; ++k) up[k] = um[k] = n.u[k];
            if (d < StateSize) xp[d] += kStep, xm[d] -= kStep;
            else up[d - StateSize] += kStep, um[d - StateSize] -= kStep;
            double fp[StateSize], fm[StateSize];
            dynamics(n.constants, xp, up, fp);
            dynamics(n.constants, xm, um, fm);
            for (int r = 0; r < StateSize; ++r)
            {
                const double difference = (fp[r] - fm[r]) / (2 * kStep);
                const double model_value = d < StateSize ? m.state_jacobian[r * StateSize + d]
                                                         : m.control_jacobian[r * ControlSize + d - StateSize];
                EXPECT_NEAR(model_value, difference, kAgreement * (1 + std::fabs(difference)))
                    << "row " << r << " d " << d;
            }
            const double slope = (cost(n, xp, up) - cost(n, xm, um)) / (2 * kStep);
            const double gradient = d < StateSize ? m.state_gradient[d] : m.control_gradient[d - StateSize];
            EXPECT_NEAR(gradient, slope, kAgreement * (1 + std::fabs(slope))) << "gradient " << d;
            if (d >= StateSize) continue;
            double ep[StateSize], em[StateSize];
            stateResidual(xp, n.reference, ep);
            stateResidual(xm, n.reference, em);
            for (int r = 0; r < StateSize; ++r) jacobian[r * StateSize + d] = (ep[r] - em[r]) / (2 * kStep);
        }
        const double *weight = n.constants.state_weight;
        for (int r = 0; r < StateSize; ++r)
            for (int c = 0; c < StateSize; ++c)
            {
                double curvature = 0;
                for (int i = 0; i < StateSize; ++i)
                    for (int k = 0; k < StateSize; ++k)
                        curvature +=
                            jacobian[i * StateSize + r] * weight[i * StateSize + k] * jacobian[k * StateSize + c];
                EXPECT_NEAR(m.state_hessian[r * StateSize + c], curvature, kAgreement * (1 + std::fabs(curvature)))
                    << "curvature " << r << ", " << c;
            }
    }
} // namespace sre::quadrotor
