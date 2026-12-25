#pragma once

#include "flight.hpp"

#include <cmath>

namespace sre::quadrotor
{
    // Each flight starts so the 0.5 s scoring window centers on the reference wrench's closest approach to an
    // actuator bound. On high_ratio_lissajous this places the window across the ~1 N thrust minimum where the
    // softplus barrier bends the optimal plan away from the flat reference.
    inline constexpr double kStartScanStep = 1e-3;

    inline double flightStart(const Constants &c, const FourierReference &reference)
    {
        double hardest = 0, closest = -1;
        for (long i = 0; i * kStartScanStep < reference.period; ++i)
        {
            const double t = i * kStartScanStep;
            double x[StateSize], u[ControlSize];
            reference.reference(c, t, x, u);
            for (int k = 0; k < ControlSize; ++k)
            {
                const double middle = 0.5 * (c.control_lower_bounds[k] + c.control_upper_bounds[k]),
                             half = 0.5 * (c.control_upper_bounds[k] - c.control_lower_bounds[k]);
                const double reach = std::fabs(u[k] - middle) / half;
                if (reach > closest) closest = reach, hardest = t;
            }
        }
        const double start = hardest - 0.5 * (kWindowStart + kFlightDuration);
        return start < 0 ? start + reference.period * std::ceil(-start / reference.period) : start;
    }
} // namespace sre::quadrotor
