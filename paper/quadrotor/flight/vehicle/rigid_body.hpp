#pragma once

#include "vehicle.hpp"

#include <Eigen/Core>

namespace flight
{
    // Section VIII-B models the simulated quadrotor plant with world-frame position, unit quaternion attitude, and
    // body-frame linear and angular velocities.
    class RigidBody
    {
    public:
        explicit RigidBody(const Vehicle &vehicle);

        State derivative(const State &x, const Control &u) const;
        Eigen::Vector3d drag(const Eigen::Vector3d &velocity) const;
        Eigen::Matrix3d dragJacobian(const Eigen::Vector3d &velocity) const;
        const Vehicle &get_vehicle() const { return vehicle_; }

    private:
        Vehicle vehicle_;
        Eigen::Matrix3d inertia_inverse_;
    };
} // namespace flight
