#pragma once

#include <cmath>

namespace birkhoff
{
    struct OrbitDynamics
    {
        double thrust_acceleration;

        void evaluate(const double *y, double u, double *f) const
        {
            const double inv_r = 1.0 / y[0];
            f[0] = y[1];
            f[1] = y[2] * y[2] * inv_r - inv_r * inv_r + thrust_acceleration * std::sin(u);
            f[2] = -y[1] * y[2] * inv_r + thrust_acceleration * std::cos(u);
            f[3] = y[2] * inv_r;
        }
        void jacobian(const double *y, double u, double *fy, double *fu) const;
        void hessianContraction(const double *y, double u, const double *mu, const double *dy, double du, double *hy,
                                double &hu) const;
    };
} // namespace birkhoff
