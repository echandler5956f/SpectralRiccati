#pragma once

#include "../model/quadrotor_model.cuh"

#include <algorithm>
#include <array>

namespace sre::quadrotor
{
    inline constexpr double kPlantStep = 5e-5;

    inline std::array<double, StateSize> plantStep(const Constants &c, const std::array<double, StateSize> &x,
                                                   const std::array<double, ControlSize> &u)
    {
        auto rate = [&](const std::array<double, StateSize> &y)
        {
            std::array<double, StateSize> d;
            dynamics(c, y.data(), u.data(), d.data());
            return d;
        };
        auto advance = [&](double a, const std::array<double, StateSize> &k)
        {
            std::array<double, StateSize> out;
            for (int e = 0; e < StateSize; ++e) out[e] = x[e] + a * k[e];
            return out;
        };
        const double h = kPlantStep;
        const std::array<double, StateSize> k1 = rate(x), k2 = rate(advance(0.5 * h, k1)),
                                            k3 = rate(advance(0.5 * h, k2)), k4 = rate(advance(h, k3));
        std::array<double, StateSize> out;
        for (int e = 0; e < StateSize; ++e) out[e] = x[e] + h / 6.0 * (k1[e] + 2 * k2[e] + 2 * k3[e] + k4[e]);
        return out;
    }

    inline std::array<double, ControlSize> saturate(const Constants &c, std::array<double, ControlSize> u)
    {
        for (int k = 0; k < ControlSize; ++k)
            u[k] = std::clamp(u[k], c.control_lower_bounds[k], c.control_upper_bounds[k]);
        return u;
    }
} // namespace sre::quadrotor
