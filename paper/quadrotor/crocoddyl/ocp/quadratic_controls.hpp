#pragma once

#include "../model/quadrotor_model.hpp"

#include <Eigen/Core>

#include <vector>

namespace crocoddyl_mpc
{
    // Crocoddyl's PolyTwoRK parameterization stacks the start, midpoint, and end controls of one RK4 interval in R^12.
    using ControlParameters = Eigen::VectorXd;

    flight::Control evaluate(const ControlParameters &parameters, double fraction);

    void shiftParameters(const std::vector<ControlParameters> &previous, double shift,
                         std::vector<ControlParameters> &controls);
} // namespace crocoddyl_mpc
