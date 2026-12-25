#pragma once

#include "orbit_transfer.cuh"

#include <vector>

namespace sre::astrodynamics
{
    struct ColdStart
    {
        std::vector<double> initial_state, rates, controls;
    };

    inline ColdStart coldStart(const OrbitTransfer::Data &data, const std::vector<double> &nodes)
    {
        // Every solver in Section VIII-A samples its ballistic cold start along the same classical RK4 trajectory with
        // step h = 1e-2.
        constexpr double kPropagationStep = 1e-2;
        const int s = int(nodes.size());
        auto rk4 = [&](const Vector<double, 4> &y, double h)
        {
            const Vector<double, 4> k1 = OrbitTransfer::dynamics(data, y, 0.0);
            const Vector<double, 4> k2 = OrbitTransfer::dynamics(data, y + (0.5 * h) * k1, 0.0);
            const Vector<double, 4> k3 = OrbitTransfer::dynamics(data, y + (0.5 * h) * k2, 0.0);
            const Vector<double, 4> k4 = OrbitTransfer::dynamics(data, y + h * k3, 0.0);
            return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        };
        ColdStart start;
        start.initial_state = {1.0, 0.0, 1.0, 0.0};
        start.rates.assign(std::size_t(4) * s, 0.0);
        start.controls.assign(std::size_t(s), 0.0);
        Vector<double, 4> grid;
        for (int c = 0; c < 4; ++c) grid(c, 0) = start.initial_state[c];
        double grid_time = 0.0;
        for (int i = 0; i < s; ++i)
        {
            const double node_time = nodes[i] * data.horizon;
            while (grid_time + kPropagationStep <= node_time)
            {
                grid = rk4(grid, kPropagationStep);
                grid_time += kPropagationStep;
            }
            const Vector<double, 4> rate = OrbitTransfer::dynamics(data, rk4(grid, node_time - grid_time), 0.0);
            for (int c = 0; c < 4; ++c) start.rates[std::size_t(c) * s + i] = rate(c, 0);
        }
        return start;
    }
} // namespace sre::astrodynamics
