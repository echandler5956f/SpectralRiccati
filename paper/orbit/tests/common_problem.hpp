#pragma once

#include <array>
#include <cmath>
#include <random>

// Every orbital-transfer harness is tested pointwise against these equations of motion and costs from (57).
namespace orbit_problem
{
    using State = std::array<double, 4>;

    inline constexpr double kHorizon = 12000.0;
    inline constexpr double kThrust = 5e-5;
    inline constexpr State kInitialState = {1.0, 0.0, 1.0, 0.0};

    inline State rate(const State &x, double u)
    {
        const auto [r, vr, vt, theta] = x;
        return {vr, vt * vt / r - 1.0 / (r * r) + kThrust * std::sin(u), -vr * vt / r + kThrust * std::cos(u), vt / r};
    }

    inline double runningCost(double u) { return 0.1 / kHorizon * (1.0 - std::cos(u)); }

    inline double terminalCost(const State &x)
    {
        const double radius = x[0] / 6.0 - 1.0, speed = std::sqrt(6.0) * x[2] - 1.0;
        return 0.5 * (radius * radius + x[1] * x[1] + speed * speed);
    }

    class Cases
    {
    public:
        static constexpr int kCount = 50;
        State state() { return {uniform(1.0, 6.5), uniform(-0.05, 0.05), uniform(0.4, 1.0), uniform(0.0, 5000.0)}; }
        double steering() { return uniform(-3.0, 3.0); }

    private:
        double uniform(double lower, double upper)
        {
            return std::uniform_real_distribution<double>(lower, upper)(generator_);
        }
        std::mt19937 generator_{20261223};
    };
} // namespace orbit_problem
