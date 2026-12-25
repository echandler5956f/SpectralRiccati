#pragma once

#include "../flight/problem.hpp"
#include "../flight/reference/reference.hpp"
#include "../flight/vehicle/rigid_body.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <unsupported/Eigen/MatrixFunctions>

#include <random>

namespace flight
{
    class Cases
    {
    public:
        static constexpr int kCount = 50;

        double time() { return kStart + 4.0 + uniform(0.0, 3.0); }

        State stateNear(const ReferencePoint &reference)
        {
            State state = reference.state();
            state.segment<3>(kPosition) += vector(0.3);
            const Eigen::Vector3d turn = vector(0.5);
            const Eigen::Quaterniond rotation(Eigen::AngleAxisd(turn.norm(), turn.normalized()));
            state.segment<4>(kAttitude) = (reference.attitude * rotation).normalized().coeffs();
            state.segment<3>(kVelocity) += vector(1.0);
            state.segment<3>(kBodyRate) += vector(1.0);
            return state;
        }

        // Sampling inside the central half of the actuator box keeps SRE's alpha = 100 softplus barrier below IEEE-754
        // double machine precision so all three controllers share the exact interior effort cost.
        Control control()
        {
            const Control middle = 0.5 * (vehicle.lower_limits + vehicle.upper_limits);
            const Control half_width = 0.5 * (vehicle.upper_limits - vehicle.lower_limits);
            Control control;
            for (int k = 0; k < control.size(); ++k) control(k) = middle(k) + half_width(k) * uniform(-0.5, 0.5);
            return control;
        }

        const Vehicle vehicle;
        const TrackingWeights weights;
        const Reference reference{vehicle, paperCurve(), kStart};

    private:
        static constexpr double kStart = 1000.0;

        double uniform(double lower, double upper)
        {
            return std::uniform_real_distribution<double>(lower, upper)(generator_);
        }
        Eigen::Vector3d vector(double size)
        {
            return size * Eigen::Vector3d(uniform(-1, 1), uniform(-1, 1), uniform(-1, 1));
        }

        std::mt19937 generator_{20261223};
    };

    // The 4x4 matrix logarithm of T_ref^-1 T gives an independent reference for Log(T_ref^-1 T) in se(3) without
    // sharing any solver's closed-form SO(3) Jacobian formula.
    inline double trackingCost(const TrackingWeights &weights, const State &state, const ReferencePoint &reference)
    {
        const auto pose = [](const Eigen::Vector3d &position, const Eigen::Quaterniond &attitude)
        {
            Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
            matrix.topLeftCorner<3, 3>() = attitude.toRotationMatrix();
            matrix.topRightCorner<3, 1>() = position;
            return matrix;
        };
        const Eigen::Quaterniond attitude(state(6), state(3), state(4), state(5));
        const Eigen::Matrix4d relative =
            pose(reference.position, reference.attitude).inverse() * pose(state.segment<3>(kPosition), attitude);
        const Eigen::Matrix4d logarithm = relative.log();
        const Eigen::Vector3d rotation(logarithm(2, 1), logarithm(0, 2), logarithm(1, 0));
        const Eigen::Vector3d translation = logarithm.topRightCorner<3, 1>();

        const Eigen::Matrix3d transport = relative.topLeftCorner<3, 3>();
        const State target = reference.state();
        const Eigen::Vector3d velocity = transport * state.segment<3>(kVelocity) - target.segment<3>(kVelocity);
        const Eigen::Vector3d body_rate = transport * state.segment<3>(kBodyRate) - target.segment<3>(kBodyRate);
        return 0.5 * (weights.position * translation.squaredNorm() + weights.attitude * rotation.squaredNorm() +
                      weights.velocity * velocity.squaredNorm() + weights.body_rate * body_rate.squaredNorm());
    }

    inline double effortCost(const TrackingWeights &weights, const Control &control, const ReferencePoint &reference)
    {
        const Control difference = control - reference.control();
        return 0.5 *
               (weights.thrust * difference(0) * difference(0) + weights.moment * difference.tail<3>().squaredNorm());
    }
} // namespace flight
