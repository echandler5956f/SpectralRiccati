#pragma once

#include "../problem.hpp"

#include <Eigen/Core>

namespace flight
{
    inline Eigen::Matrix<double, 12, 1> trackingDiagonal(const TrackingWeights &weights)
    {
        Eigen::Matrix<double, 12, 1> diagonal;
        diagonal << Eigen::Vector3d::Constant(weights.position), Eigen::Vector3d::Constant(weights.attitude),
            Eigen::Vector3d::Constant(weights.velocity), Eigen::Vector3d::Constant(weights.body_rate);
        return diagonal;
    }

    inline Eigen::Vector4d effortDiagonal(const TrackingWeights &weights)
    {
        return {weights.thrust, weights.moment, weights.moment, weights.moment};
    }
} // namespace flight
