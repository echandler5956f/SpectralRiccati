#pragma once

#include "../../flight/vehicle/vehicle.hpp"

#include <crocoddyl/multibody/states/multibody.hpp>
#include <pinocchio/multibody/model.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <memory>

namespace crocoddyl_mpc
{
    inline constexpr int kControls = 4;

    struct QuadrotorModel
    {
        explicit QuadrotorModel(const flight::Vehicle &vehicle);

        std::shared_ptr<pinocchio::Model> pinocchio;
        std::shared_ptr<crocoddyl::StateMultibody> state;
        pinocchio::FrameIndex body_frame = 0;
    };

    Eigen::Quaterniond attitudeOf(const Eigen::Ref<const Eigen::VectorXd> &state);
    flight::State unitState(const Eigen::Ref<const Eigen::VectorXd> &state);
    // Double normalization preserves last-bit floating-point parity with the recorded benchmark flights.
    Eigen::VectorXd solverState(const flight::State &state);
} // namespace crocoddyl_mpc
