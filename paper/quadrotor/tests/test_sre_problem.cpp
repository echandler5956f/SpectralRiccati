#include "../sre/dual_quaternion_state.hpp"
#include "../sre/tracking_constants.hpp"
#include "common_problem.hpp"

#include "quadrotor/model/tracking_cost.cuh"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>

namespace flight
{
    namespace quadrotor = sre::quadrotor;

    namespace
    {
        // Differentiating q_d = (1/2) (p, 0) q_r pushes the 13-state plant derivative forward into 14-state
        // dual-quaternion coordinates.
        sre_mpc::DualQuaternionState encodeRate(const State &state, const State &rate)
        {
            const double p[4] = {state(0), state(1), state(2), 0.0}, dp[4] = {rate(0), rate(1), rate(2), 0.0};
            const double *q = state.data() + kAttitude, *dq = rate.data() + kAttitude;
            double moved[4], turned[4];
            quadrotor::multiply(dp, q, moved);
            quadrotor::multiply(p, dq, turned);
            sre_mpc::DualQuaternionState encoded;
            for (int k = 0; k < 4; ++k)
            {
                encoded[quadrotor::Qd + k] = 0.5 * (moved[k] + turned[k]);
                encoded[quadrotor::Qr + k] = dq[k];
            }
            std::copy_n(rate.data() + kVelocity, 6, encoded.data() + quadrotor::V);
            return encoded;
        }
    } // namespace

    TEST(SreProblem, FliesTheSimulatedVehicle)
    {
        Cases cases;
        const RigidBody body(cases.vehicle);
        const auto constants = sre_mpc::trackingConstants(cases.vehicle, cases.weights);
        for (int i = 0; i < Cases::kCount; ++i)
        {
            const State state = cases.stateNear(cases.reference.at(cases.time()));
            const Control control = cases.control();
            const auto expected = encodeRate(state, body.derivative(state, control));
            sre_mpc::DualQuaternionState rate;
            quadrotor::dynamics(constants, sre_mpc::encode(state).data(), control.data(), rate.data());
            for (int k = 0; k < quadrotor::StateSize; ++k) EXPECT_NEAR(rate[k], expected[k], 1e-11) << "entry " << k;
        }
    }

    TEST(SreProblem, MinimizesTheCommonCost)
    {
        Cases cases;
        const auto constants = sre_mpc::trackingConstants(cases.vehicle, cases.weights);
        for (int i = 0; i < Cases::kCount; ++i)
        {
            const ReferencePoint reference = cases.reference.at(cases.time());
            const State state = cases.stateNear(reference);
            const Control control = cases.control();
            const auto target = sre_mpc::encode(reference.state());
            const auto encoded = sre_mpc::encodeNear(state, target);
            const double tracking = trackingCost(cases.weights, state, reference);
            const double effort = effortCost(cases.weights, control, reference);
            EXPECT_NEAR(quadrotor::trackingCost(encoded.data(), target.data(), constants.state_weight), tracking,
                        1e-12 * tracking);
            EXPECT_NEAR(quadrotor::trackingCost(encoded.data(), target.data(), constants.boundary_weight), tracking,
                        1e-12 * tracking);
            EXPECT_NEAR(quadrotor::controlCost(constants, control.data(), reference.control().data()), effort,
                        1e-12 * effort);
        }
    }

    TEST(SreProblem, MatchesTheLibrarysConstants)
    {
        const auto constants = sre_mpc::trackingConstants(Vehicle{}, TrackingWeights{});
        const auto flown = quadrotor::paperConstants();
        const auto expectEqual = [](const auto &a, const auto &b)
        { EXPECT_TRUE(std::equal(std::begin(a), std::end(a), std::begin(b))); };
        EXPECT_EQ(constants.mass, flown.mass);
        expectEqual(constants.inertia, flown.inertia);
        expectEqual(constants.inertia_inverse, flown.inertia_inverse);
        expectEqual(constants.gravity_world, flown.gravity_world);
        expectEqual(constants.thrust_axis_body, flown.thrust_axis_body);
        EXPECT_EQ(constants.quaternion_stabilization_gain, flown.quaternion_stabilization_gain);
        expectEqual(constants.state_weight, flown.state_weight);
        expectEqual(constants.command_weight, flown.command_weight);
        expectEqual(constants.boundary_weight, flown.boundary_weight);
        EXPECT_EQ(constants.softplus_alpha, flown.softplus_alpha);
        expectEqual(constants.control_lower_bounds, flown.control_lower_bounds);
        expectEqual(constants.control_upper_bounds, flown.control_upper_bounds);
    }
} // namespace flight
