#pragma once

#include "../reference/fourier_reference.cuh"

#include <array>
#include <cmath>

namespace sre::quadrotor
{
    // Initial perturbation magnitudes are scaled to the closed-loop decay rate so transients drop below 0.1 um before
    // the scoring window.
    struct Perturbation
    {
        double position, attitude, velocity, rate;
    };
    inline constexpr Perturbation kPerturbation{1e-6, 2e-6, 1e-5, 2e-5};

    inline std::array<double, 3> fibonacciDirection(int i, int n)
    {
        const double golden_angle = 3.14159265358979323846 * (3.0 - std::sqrt(5.0));
        const double z = 1.0 - (2 * i + 1.0) / n, r = std::sqrt(1.0 - z * z);
        return {r * std::cos(golden_angle * i), r * std::sin(golden_angle * i), z};
    }

    inline std::array<double, StateSize> perturbedStart(const Constants &c, const FourierReference &reference,
                                                        double start, int p, int problems)
    {
        std::array<double, StateSize> x;
        double u[ControlSize];
        reference.reference(c, start, x.data(), u);
        const int n = 4 * problems;
        const std::array<double, 3> dp = fibonacciDirection(4 * p, n), dtheta = fibonacciDirection(4 * p + 1, n),
                                    dv = fibonacciDirection(4 * p + 2, n), dw = fibonacciDirection(4 * p + 3, n);
        double position[3];
        decodePosition(x.data() + Qd, x.data() + Qr, position);
        const double half = 0.5 * kPerturbation.attitude, sine = std::sin(half);
        const double rotation[4] = {sine * dtheta[0], sine * dtheta[1], sine * dtheta[2], std::cos(half)};
        double qr[4], qd[4];
        multiply(x.data() + Qr, rotation, qr);
        const double moved[4] = {position[0] + kPerturbation.position * dp[0],
                                 position[1] + kPerturbation.position * dp[1],
                                 position[2] + kPerturbation.position * dp[2], 0.0};
        multiply(moved, qr, qd);
        for (int k = 0; k < 4; ++k)
        {
            x[Qr + k] = qr[k];
            x[Qd + k] = 0.5 * qd[k];
        }
        for (int k = 0; k < 3; ++k)
        {
            x[V + k] += kPerturbation.velocity * dv[k];
            x[Omega + k] += kPerturbation.rate * dw[k];
        }
        return x;
    }
} // namespace sre::quadrotor
