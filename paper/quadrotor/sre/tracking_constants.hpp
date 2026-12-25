#pragma once

#include "../flight/problem.hpp"
#include "../flight/vehicle/vehicle.hpp"

#include "quadrotor/model/quadrotor_model.cuh"

namespace sre_mpc
{
    sre::quadrotor::Constants trackingConstants(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights);
} // namespace sre_mpc
