#pragma once

#include "rti_control.hpp"

#include "sre/sqp/sqp_settings.hpp"

#include <stdexcept>
#include <vector>

namespace sre::quadrotor
{
    inline SqpSettings rtiSettings(const ControllerSettings &settings)
    {
        SqpSettings sqp;
        // Every RTI tick applies one full Gauss-Newton step to refresh the plan and HJB gains, skipping post-step
        // merit evaluation and early KKT termination.
        sqp.min_iterations = sqp.max_iterations = 1;
        sqp.evaluate_last_iterate = false;
        sqp.krylov_tolerance = settings.krylov_tolerance;
        sqp.krylov_max_iterations = settings.krylov_max_iterations;
        sqp.krylov_cycle_length = settings.krylov_max_iterations;
        sqp.line_search = false;
        sqp.gains = true;
        return sqp;
    }

    inline std::vector<double> gainTimes(const ControllerSettings &settings)
    {
        if (settings.gain_samples < 1 || (settings.gain_samples - 1) * settings.gain_spacing > settings.horizon)
            throw std::invalid_argument("the gain table must hold a sample and lie in the window");
        std::vector<double> times;
        for (int q = 0; q < settings.gain_samples; ++q) times.push_back(q * settings.gain_spacing / settings.horizon);
        return times;
    }
} // namespace sre::quadrotor
