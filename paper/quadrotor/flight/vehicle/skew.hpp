#pragma once

#include <Eigen/Core>

namespace flight
{
    inline Eigen::Matrix3d skew(const Eigen::Vector3d &a)
    {
        Eigen::Matrix3d matrix;
        matrix << 0.0, -a(2), a(1), a(2), 0.0, -a(0), -a(1), a(0), 0.0;
        return matrix;
    }

    inline Eigen::Vector3d axial(const Eigen::Matrix3d &matrix)
    {
        const Eigen::Vector3d twice(matrix(2, 1) - matrix(1, 2), matrix(0, 2) - matrix(2, 0),
                                    matrix(1, 0) - matrix(0, 1));
        return 0.5 * twice;
    }
} // namespace flight
