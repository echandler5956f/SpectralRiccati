#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>

namespace acados_mpc
{
    // Section VIII-B defines the state tracking residual from Log(T_ref^-1 T) in se(3) together with linear and
    // angular velocities transported into the reference body frame by R_ref^T R.
    template <typename Scalar>
    Eigen::Matrix<Scalar, 12, 1> trackingResidual(const Eigen::Matrix<Scalar, 13, 1> &state,
                                                  const Eigen::Matrix<Scalar, 13, 1> &reference)
    {
        using std::atan2, std::cos, std::sin, std::sqrt;
        using Vector3 = Eigen::Matrix<Scalar, 3, 1>;
        const Eigen::Quaternion<Scalar> attitude(state(6), state(3), state(4), state(5));
        const Eigen::Quaternion<Scalar> reference_attitude(reference(6), reference(3), reference(4), reference(5));
        const auto q = attitude.normalized();
        const auto q_ref = reference_attitude.normalized();
        const auto rotation = q.toRotationMatrix();
        const auto rotation_reference = q_ref.toRotationMatrix();
        const auto transport = rotation_reference.transpose() * rotation;

        // Fifth-order Taylor series for the SO(3) logarithm and its inverse left Jacobian avoid 0/0 cancellations
        // near zero rotation angle so forward-mode derivatives remain smooth at coincidence.
        Eigen::Quaternion<Scalar> relative = q_ref.conjugate() * q;
        if (relative.w() < Scalar(0)) relative.coeffs() *= Scalar(-1);
        const Vector3 eta = relative.vec();
        const Scalar radius_squared = eta.squaredNorm();
        Scalar log_scale;
        if (radius_squared < Scalar(1.0e-16))
        {
            const Scalar inverse_scalar = Scalar(1) / relative.w();
            const Scalar ratio_squared = radius_squared * inverse_scalar * inverse_scalar;
            log_scale = Scalar(2) * inverse_scalar *
                        (Scalar(1) - ratio_squared / Scalar(3) + ratio_squared * ratio_squared / Scalar(5));
        }
        else
        {
            const Scalar radius = sqrt(radius_squared);
            log_scale = Scalar(2) * atan2(radius, relative.w()) / radius;
        }
        const Vector3 rotation_log = log_scale * eta;

        Eigen::Matrix<Scalar, 3, 3> rotation_log_skew;
        rotation_log_skew << Scalar(0), -rotation_log.z(), rotation_log.y(), rotation_log.z(), Scalar(0),
            -rotation_log.x(), -rotation_log.y(), rotation_log.x(), Scalar(0);
        const Scalar angle_squared = rotation_log.squaredNorm();
        Scalar square_coefficient;
        if (angle_squared < Scalar(1.0e-8))
        {
            square_coefficient =
                Scalar(1.0 / 12.0) + angle_squared / Scalar(720.0) + angle_squared * angle_squared / Scalar(30240.0);
        }
        else
        {
            const Scalar angle = sqrt(angle_squared);
            const Scalar half_angle = Scalar(0.5) * angle;
            square_coefficient = Scalar(1) / angle_squared - cos(half_angle) / (Scalar(2) * angle * sin(half_angle));
        }
        const auto inverse_left_jacobian = Eigen::Matrix<Scalar, 3, 3>::Identity() - Scalar(0.5) * rotation_log_skew +
                                           square_coefficient * rotation_log_skew * rotation_log_skew;

        Eigen::Matrix<Scalar, 12, 1> residual;
        residual.template segment<3>(0) = inverse_left_jacobian * rotation_reference.transpose() *
                                          (state.template head<3>() - reference.template head<3>());
        residual.template segment<3>(3) = rotation_log;
        residual.template segment<3>(6) = transport * state.template segment<3>(7) - reference.template segment<3>(7);
        residual.template segment<3>(9) = transport * state.template segment<3>(10) - reference.template segment<3>(10);
        return residual;
    }
} // namespace acados_mpc
