#pragma once

#include "../vehicle/vehicle.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace flight
{
    struct FlatOutput
    {
        Eigen::Vector3d position = Eigen::Vector3d::Zero();
        Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
        Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();
        Eigen::Vector3d jerk = Eigen::Vector3d::Zero();
        Eigen::Vector3d snap = Eigen::Vector3d::Zero();
        Eigen::Vector3d crackle = Eigen::Vector3d::Zero();
    };

    struct ReferencePoint
    {
        Eigen::Vector3d position = Eigen::Vector3d::Zero();
        Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
        Eigen::Quaterniond attitude = Eigen::Quaterniond::Identity();
        Eigen::Vector3d body_rate = Eigen::Vector3d::Zero();
        double thrust = 0.0;
        Eigen::Vector3d moment = Eigen::Vector3d::Zero();

        State state() const;
        Control control() const;
    };

    ReferencePoint referencePoint(const Vehicle &vehicle, const FlatOutput &output);
} // namespace flight
