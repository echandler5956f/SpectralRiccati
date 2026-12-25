#include "orbit_objective.hpp"

#include <array>
#include <cmath>

namespace birkhoff
{
    namespace
    {
        constexpr double kSteeringCostWeight = 1e-1;
        constexpr double kTargetRadius = 6.0;
        constexpr int TerminalSize = 3;
        constexpr std::array<double, TerminalSize> TerminalOffset = {1.0, 0.0, 1.0};

        std::array<double, TerminalSize> terminalScale()
        {
            return {1.0 / kTargetRadius, 1.0, std::sqrt(kTargetRadius)};
        }
    } // namespace

    double OrbitObjective::terminalCost(const Vector &x) const
    {
        const std::array<double, TerminalSize> scale = terminalScale();
        double cost = 0.0;
        for (int i = 0; i < TerminalSize; ++i)
        {
            const double residual = scale[i] * x[layout_.finalStateOffset() + i] - TerminalOffset[i];
            cost += 0.5 * residual * residual;
        }
        return cost;
    }

    double OrbitObjective::runningCost(const Vector &x) const
    {
        const double *w = weights_.data();
        double sum = 0.0;
        for (int k = 0; k < layout_.num_nodes; ++k)
        {
            const double half_sine = std::sin(0.5 * x[layout_.controlOffset() + k]);
            sum += w[k] * 2.0 * half_sine * half_sine;
        }
        return 0.5 * kSteeringCostWeight * sum;
    }

    void OrbitObjective::gradient(const Vector &x, Vector &g) const
    {
        setZero(g);
        const double *w = weights_.data();
        const int control = layout_.controlOffset(), final_state = layout_.finalStateOffset();
        for (int k = 0; k < layout_.num_nodes; ++k)
            g[control + k] = 0.5 * kSteeringCostWeight * w[k] * std::sin(x[control + k]);
        const std::array<double, TerminalSize> scale = terminalScale();
        for (int i = 0; i < TerminalSize; ++i)
            g[final_state + i] = scale[i] * (scale[i] * x[final_state + i] - TerminalOffset[i]);
    }

    void OrbitObjective::applyHessian(const Vector &x, const Vector &v, Vector &hv) const
    {
        setZero(hv);
        const double *w = weights_.data();
        const int control = layout_.controlOffset(), final_state = layout_.finalStateOffset();
        for (int k = 0; k < layout_.num_nodes; ++k)
            hv[control + k] = 0.5 * kSteeringCostWeight * w[k] * std::cos(x[control + k]) * v[control + k];
        const std::array<double, TerminalSize> scale = terminalScale();
        for (int i = 0; i < TerminalSize; ++i) hv[final_state + i] = scale[i] * scale[i] * v[final_state + i];
    }
} // namespace birkhoff
