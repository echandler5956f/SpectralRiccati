#pragma once

#include "cgpops_gov.hpp"

#include <array>

namespace orbit
{
    using State = std::array<double, 4>;

    // Fixed-step RK4 integration with h = 10^-2 under u = 0 matches the ballistic cold start shared across
    // Section VIII-A.
    class ColdStart
    {
    public:
        State at(double time)
        {
            while (grid_time_ + kStep <= time)
            {
                grid_ = step(grid_, kStep);
                grid_time_ += kStep;
            }
            return step(grid_, time - grid_time_);
        }

        static constexpr State kInitialState = {1.0, 0.0, 1.0, 0.0};

    private:
        static constexpr double kStep = 1e-2;

        static State rate(const State &x)
        {
            const double inverse = 1.0 / x[0];
            return {x[1], x[2] * x[2] * inverse - inverse * inverse, -x[1] * x[2] * inverse + kThrust, x[2] * inverse};
        }
        static State advance(const State &x, double h, const State &k)
        {
            return {x[0] + h * k[0], x[1] + h * k[1], x[2] + h * k[2], x[3] + h * k[3]};
        }
        static State step(const State &x, double h)
        {
            const State k1 = rate(x), k2 = rate(advance(x, 0.5 * h, k1)), k3 = rate(advance(x, 0.5 * h, k2)),
                        k4 = rate(advance(x, h, k3));
            State next;
            for (int c = 0; c < 4; ++c) next[c] = x[c] + (h / 6.0) * (k1[c] + 2.0 * k2[c] + 2.0 * k3[c] + k4[c]);
            return next;
        }

        State grid_ = kInitialState;
        double grid_time_ = 0.0;
    };
} // namespace orbit
