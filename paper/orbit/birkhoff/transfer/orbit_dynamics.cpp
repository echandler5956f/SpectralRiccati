#include "orbit_dynamics.hpp"

#include <cmath>

namespace birkhoff
{
    void OrbitDynamics::jacobian(const double *y, double u, double *fy, double *fu) const
    {
        const double inv_r = 1.0 / y[0];
        const double inv_r2 = inv_r * inv_r;
        fy[0] = 0.0;
        fy[1] = -y[2] * y[2] * inv_r2 + 2.0 * inv_r2 * inv_r;
        fy[2] = y[1] * y[2] * inv_r2;
        fy[3] = -y[2] * inv_r2;
        fy[4] = 1.0;
        fy[5] = 0.0;
        fy[6] = -y[2] * inv_r;
        fy[7] = 0.0;
        fy[8] = 0.0;
        fy[9] = 2.0 * y[2] * inv_r;
        fy[10] = -y[1] * inv_r;
        fy[11] = inv_r;
        fy[12] = fy[13] = fy[14] = fy[15] = 0.0;
        fu[0] = 0.0;
        fu[1] = thrust_acceleration * std::cos(u);
        fu[2] = -thrust_acceleration * std::sin(u);
        fu[3] = 0.0;
    }

    void OrbitDynamics::hessianContraction(const double *y, double u, const double *mu, const double *dy, double du,
                                           double *hy, double &hu) const
    {
        const double inv_r = 1.0 / y[0];
        const double inv_r2 = inv_r * inv_r;
        const double inv_r3 = inv_r2 * inv_r;
        const double h_rr = mu[1] * (2.0 * y[2] * y[2] * inv_r3 - 6.0 * inv_r2 * inv_r2) +
                            mu[2] * (-2.0 * y[1] * y[2] * inv_r3) + mu[3] * (2.0 * y[2] * inv_r3);
        const double h_r_vr = mu[2] * y[2] * inv_r2;
        const double h_r_vt = mu[1] * (-2.0 * y[2] * inv_r2) + mu[2] * y[1] * inv_r2 - mu[3] * inv_r2;
        const double h_vr_vt = -mu[2] * inv_r;
        const double h_vt_vt = 2.0 * mu[1] * inv_r;
        hy[0] = h_rr * dy[0] + h_r_vr * dy[1] + h_r_vt * dy[2];
        hy[1] = h_r_vr * dy[0] + h_vr_vt * dy[2];
        hy[2] = h_r_vt * dy[0] + h_vr_vt * dy[1] + h_vt_vt * dy[2];
        hy[3] = 0.0;
        hu = -thrust_acceleration * (mu[1] * std::sin(u) + mu[2] * std::cos(u)) * du;
    }
} // namespace birkhoff
