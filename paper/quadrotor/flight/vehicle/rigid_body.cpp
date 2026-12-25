#include "rigid_body.hpp"

#include "skew.hpp"

#include <Eigen/Geometry>
#include <Eigen/LU>

namespace flight
{
    namespace
    {
        using QuaternionRate = Eigen::Matrix<double, 4, 3>;

        Eigen::Matrix4d leftProduct(const Eigen::Vector4d &q)
        {
            const Eigen::Vector3d vector = q.head<3>();
            Eigen::Matrix4d product = Eigen::Matrix4d::Zero();
            product.block<3, 3>(0, 0) = q(3) * Eigen::Matrix3d::Identity() + skew(vector);
            product.block<3, 1>(0, 3) = vector;
            product.block<1, 3>(3, 0) = -vector.transpose();
            product(3, 3) = q(3);
            return product;
        }

        Eigen::Matrix3d rotationMatrix(const Eigen::Vector4d &q)
        {
            const Eigen::Vector3d v = q.head<3>();
            const double w = q(3);
            return ((w * w - v.dot(v)) * Eigen::Matrix3d::Identity() + 2.0 * (v * v.transpose()) + 2.0 * w * skew(v)) /
                   q.squaredNorm();
        }
    } // namespace

    RigidBody::RigidBody(const Vehicle &vehicle) : vehicle_(vehicle), inertia_inverse_(vehicle.inertia.inverse()) {}

    State RigidBody::derivative(const State &x, const Control &u) const
    {
        const Eigen::Vector4d q = x.segment<4>(kAttitude);
        const Eigen::Matrix3d rotation = rotationMatrix(q);
        const Eigen::Vector3d v = x.segment<3>(kVelocity);
        const Eigen::Vector3d omega = x.segment<3>(kBodyRate);
        const double stabilization = vehicle_.quaternion_gain * (1.0 - q.squaredNorm());
        const Eigen::Vector3d specific_force = u(0) / vehicle_.mass * vehicle_.thrust_axis_body + drag(v);

        State rate;
        rate.segment<3>(kPosition) = rotation * v;
        rate.segment<4>(kAttitude) = 0.5 * leftProduct(q) * (QuaternionRate::Identity() * omega) + stabilization * q;
        rate.segment<3>(kVelocity) = specific_force + rotation.transpose() * vehicle_.gravity_world - omega.cross(v);
        rate.segment<3>(kBodyRate) = inertia_inverse_ * (u.tail<3>() - omega.cross(vehicle_.inertia * omega));
        return rate;
    }

    Eigen::Vector3d RigidBody::drag(const Eigen::Vector3d &velocity) const
    {
        const auto v = velocity.array();
        return (-(vehicle_.drag_linear_body.array() + vehicle_.drag_quadratic_body.array() * v.abs()) * v).matrix();
    }

    Eigen::Matrix3d RigidBody::dragJacobian(const Eigen::Vector3d &velocity) const
    {
        const Eigen::Array3d speed = velocity.array().abs();
        return (-(vehicle_.drag_linear_body.array() + 2.0 * vehicle_.drag_quadratic_body.array() * speed))
            .matrix()
            .asDiagonal();
    }
} // namespace flight
