#pragma once

#include "../flight/vehicle/vehicle.hpp"

#include "quadrotor/model/quadrotor_model.cuh"

#include <array>

namespace sre_mpc
{
    using DualQuaternionState = std::array<double, sre::quadrotor::StateSize>;

    DualQuaternionState encode(const flight::State &state);
    // Antipodal dual quaternions (q_d, q_r) and (-q_d, -q_r) represent the same rigid-body pose in SE(3).
    // Aligning each sample with its neighbor keeps a trajectory on one continuous sheet of the double cover so global
    // polynomial collocation sees no artificial sign jump.
    DualQuaternionState encodeNear(const flight::State &state, const DualQuaternionState &neighbour);
} // namespace sre_mpc
