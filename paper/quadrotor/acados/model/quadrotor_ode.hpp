#pragma once

#include "../../flight/vehicle/vehicle.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/LU>

namespace acados_mpc
{
    // Stronger Baumgarte damping inside the GL4 collocation stages suppresses quaternion norm drift across coarse
    // shooting intervals without altering the simulated plant.
    inline constexpr double kAttitudeNormGain = 10.0;

    template <typename Scalar>
    Eigen::Matrix<Scalar, 13, 1> stateRate(const Eigen::Matrix<Scalar, 13, 1> &state,
                                           const Eigen::Matrix<Scalar, 4, 1> &control, const flight::Vehicle &vehicle)
    {
        using Vector3 = Eigen::Matrix<Scalar, 3, 1>;
        using Matrix3 = Eigen::Matrix<Scalar, 3, 3>;
        Eigen::Quaternion<Scalar> attitude(state(6), state(3), state(4), state(5));
        attitude.coeffs() /= attitude.norm();
        const Matrix3 rotation = attitude.toRotationMatrix();
        const Vector3 velocity = state.template segment<3>(7);
        const Vector3 angular_velocity = state.template tail<3>();
        const Vector3 gravity = vehicle.gravity_world.template cast<Scalar>();
        const Vector3 thrust_axis = vehicle.thrust_axis_body.normalized().template cast<Scalar>();
        const Matrix3 inertia = vehicle.inertia.template cast<Scalar>();
        const Matrix3 inertia_inverse = vehicle.inertia.inverse().template cast<Scalar>();

        Eigen::Matrix<Scalar, 13, 1> rate;
        rate.template head<3>() = rotation * velocity;
        rate(3) = Scalar(0.5) * (attitude.w() * angular_velocity.x() + attitude.y() * angular_velocity.z() -
                                 attitude.z() * angular_velocity.y());
        rate(4) = Scalar(0.5) * (attitude.w() * angular_velocity.y() + attitude.z() * angular_velocity.x() -
                                 attitude.x() * angular_velocity.z());
        rate(5) = Scalar(0.5) * (attitude.w() * angular_velocity.z() + attitude.x() * angular_velocity.y() -
                                 attitude.y() * angular_velocity.x());
        rate(6) = Scalar(-0.5) * attitude.vec().dot(angular_velocity);
        const Eigen::Matrix<Scalar, 4, 1> raw_attitude = state.template segment<4>(3);
        rate.template segment<4>(3) += Scalar(kAttitudeNormGain) * (Scalar(1.0) - raw_attitude.norm()) * raw_attitude;

        Vector3 drag;
        for (int axis = 0; axis < 3; ++axis)
        {
            using std::abs;
            drag(axis) = Scalar(vehicle.drag_linear_body(axis)) * velocity(axis) +
                         Scalar(vehicle.drag_quadratic_body(axis)) * abs(velocity(axis)) * velocity(axis);
        }
        rate.template segment<3>(7) = control(0) / Scalar(vehicle.mass) * thrust_axis + rotation.transpose() * gravity -
                                      angular_velocity.cross(velocity) - drag;
        rate.template tail<3>() =
            inertia_inverse * (control.template tail<3>() - angular_velocity.cross(inertia * angular_velocity));
        return rate;
    }
} // namespace acados_mpc
