#pragma once

#include <Eigen/Core>

namespace flight
{
    using State = Eigen::Matrix<double, 13, 1>;
    inline constexpr int kPosition = 0, kAttitude = 3, kVelocity = 7, kBodyRate = 10;

    using Control = Eigen::Vector4d;

    struct Vehicle
    {
        double mass = 0.875;
        Eigen::Matrix3d inertia = Eigen::Vector3d(0.00394211, 0.00417082, 0.00281995).asDiagonal();
        Eigen::Vector3d gravity_world{0.0, 0.0, -9.80665};
        Eigen::Vector3d thrust_axis_body = Eigen::Vector3d::UnitZ();
        Eigen::Vector3d drag_linear_body = Eigen::Vector3d::Zero();
        Eigen::Vector3d drag_quadratic_body = Eigen::Vector3d::Zero();
        double quaternion_gain = 1.0;
        Control lower_limits{0.0, -2.6, -2.6, -0.35};
        Control upper_limits{60.0, 2.6, 2.6, 0.35};
    };
} // namespace flight
