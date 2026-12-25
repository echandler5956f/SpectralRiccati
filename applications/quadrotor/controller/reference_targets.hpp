#pragma once

#include "../model/quadrotor_model.cuh"

namespace sre::quadrotor
{
    struct ReferenceTargets
    {
        int stages;
        const Constants *constants;
        const double *nodes, *horizons, *tick_times;
        double *states, *controls, *boundary;
    };
} // namespace sre::quadrotor
