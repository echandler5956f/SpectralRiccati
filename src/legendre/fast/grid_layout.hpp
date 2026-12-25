#pragma once

namespace sre::legendre
{
    inline constexpr double kGridPi = 3.14159265358979323846;
    // Gauss-Legendre nodes stay within kNodeDrift = 0.1 oversampled grid spacings of their uniform asymptotic base.
    inline constexpr double kNodeDrift = 0.1;

    struct GridLayout
    {
        long stages;
        long half_size;
        double node_fraction;
        double samples_per_radian;

        GridLayout(long stages, long half_size)
            : stages(stages), half_size(half_size), node_fraction(1.0 / (2 * stages + 1)),
              samples_per_radian(2.0 * half_size / kGridPi)
        {
        }
        double nodeSpacing() const { return 4.0 * half_size * node_fraction; }
    };
} // namespace sre::legendre
