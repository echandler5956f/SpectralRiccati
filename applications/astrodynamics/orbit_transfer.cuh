#pragma once

#include "sre/problem/stage_model.hpp"

#include <cmath>

namespace sre::astrodynamics
{
    // Section VIII-A formulates the 775.6-revolution planar low-thrust transfer (57) in polar state r, v_r, v_t, theta
    // and steering angle u. The Bolza objective pairs the running steering cost with a terminal penalty targeting the
    // circular orbit r = 6 at free final angle. Each SQP subproblem uses the exact Lagrangian Hessian in both state
    // and control.
    struct OrbitTransfer
    {
        static constexpr int State = 4;
        static constexpr int Control = 1;

        struct Data
        {
            double horizon;
            double thrust;
            double steering_weight;
            double curvature_floor;
        };

        // Flooring the control Hessian at 0.1 w_u / T caps eliminated authority B R^{-1} B^T at ten times its
        // cold-start scale when early iterates enter nonconvex steering angles.
        static Data benchmark(double horizon = 12000.0)
        {
            constexpr double kThrust = 5e-5;
            constexpr double kSteeringWeight = 0.1;
            constexpr double kFloorFraction = 0.1;
            return {horizon, kThrust, kSteeringWeight, kFloorFraction * kSteeringWeight / horizon};
        }

        template <class Real>
        SRE_HD static Vector<Real, 4> dynamics(const Data &d, const Vector<Real, 4> &y, Real u)
        {
            const Real inv_r = Real(1) / y(0, 0);
            Vector<Real, 4> f;
            f(0, 0) = y(1, 0);
            f(1, 0) = y(2, 0) * y(2, 0) * inv_r - inv_r * inv_r + Real(d.thrust) * sin(u);
            f(2, 0) = -y(1, 0) * y(2, 0) * inv_r + Real(d.thrust) * cos(u);
            f(3, 0) = y(2, 0) * inv_r;
            return f;
        }

        // The half-angle identity 1 - cos u = 2 sin^2(u / 2) avoids subtractive cancellation near tangential thrusting.
        template <class Real>
        SRE_HD static Real runningCost(const Data &d, Real u)
        {
            const Real half_sine = sin(Real(0.5) * u);
            return Real(d.steering_weight / d.horizon) * Real(2) * half_sine * half_sine;
        }

        template <int W>
        struct Work
        {
            SRE_HD explicit Work(TeamArena<W> &) {}
        };

        template <int W>
        SRE_HD static void linearize(const Team<W> &team, const Data &d, int, int, int, const double *y,
                                     const double *control, const double *lambda, const StageArrays<4, 1> &m, Work<W> &)
        {
            if (team.lane == 0)
            {
                const double u = control[0], r = y[0], vr = y[1], vt = y[2];
                const double inv_r = 1.0 / r, inv_r2 = inv_r * inv_r, inv_r3 = inv_r2 * inv_r;
                const double l1 = lambda[1], l2 = lambda[2], l3 = lambda[3];
                Vector<double, 4> state;
                for (int e = 0; e < 4; ++e) state.entries[e] = y[e];
                const Vector<double, 4> f = dynamics(d, state, u);
                for (int e = 0; e < 4; ++e) m.dynamics[e] = f.entries[e];
                double *a = m.state_jacobian, *q = m.state_hessian;
                for (int e = 0; e < 16; ++e) a[e] = q[e] = 0.0;
                a[0 * 4 + 1] = 1.0;
                a[1 * 4 + 0] = -vt * vt * inv_r2 + 2.0 * inv_r3;
                a[1 * 4 + 2] = 2.0 * vt * inv_r;
                a[2 * 4 + 0] = vr * vt * inv_r2;
                a[2 * 4 + 1] = -vt * inv_r;
                a[2 * 4 + 2] = -vr * inv_r;
                a[3 * 4 + 0] = -vt * inv_r2;
                a[3 * 4 + 2] = inv_r;
                m.control_jacobian[0] = 0.0;
                m.control_jacobian[1] = d.thrust * cos(u);
                m.control_jacobian[2] = -d.thrust * sin(u);
                m.control_jacobian[3] = 0.0;
                // Polar angle theta is cyclic, so its row and column in lambda^T f_yy vanish.
                q[0 * 4 + 0] = l1 * (2.0 * vt * vt * inv_r3 - 6.0 * inv_r2 * inv_r2) - l2 * 2.0 * vr * vt * inv_r3 +
                               l3 * 2.0 * vt * inv_r3;
                q[0 * 4 + 1] = q[1 * 4 + 0] = l2 * vt * inv_r2;
                q[0 * 4 + 2] = q[2 * 4 + 0] = -l1 * 2.0 * vt * inv_r2 + l2 * vr * inv_r2 - l3 * inv_r2;
                q[1 * 4 + 2] = q[2 * 4 + 1] = -l2 * inv_r;
                q[2 * 4 + 2] = l1 * 2.0 * inv_r;
                const double weight = d.steering_weight / d.horizon;
                const double curvature = weight * cos(u) - d.thrust * (l1 * sin(u) + l2 * cos(u));
                m.control_hessian[0] = curvature < d.curvature_floor ? d.curvature_floor : curvature;
                for (int r = 0; r < 4; ++r) m.cross_hessian[r] = m.state_gradient[r] = 0.0;
                m.control_gradient[0] = weight * sin(u);
            }
        }

        template <class Real>
        SRE_HD static StageValue<4, Real> evaluate(const Data &d, int, int, const Vector<Real, 4> &y,
                                                   const Vector<Real, 1> &u)
        {
            return {dynamics(d, y, u(0, 0)), runningCost(d, u(0, 0))};
        }

        SRE_HD static constexpr double terminalScale(int i)
        {
            return i == 0 ? 1.0 / 6.0 : i == 1 ? 1.0 : 2.449489742783178;
        }
        SRE_HD static constexpr double terminalTarget(int i) { return i == 1 ? 0.0 : 1.0; }
        template <class Real>
        SRE_HD static Real terminalCost(const Data &, int, const Vector<Real, 4> &y)
        {
            Real cost = Real(0);
            for (int i = 0; i < 3; ++i)
            {
                const Real residual = Real(terminalScale(i)) * y(i, 0) - Real(terminalTarget(i));
                cost += Real(0.5) * residual * residual;
            }
            return cost;
        }
        template <int W>
        SRE_HD static void terminal(const Team<W> &team, const Data &, int, int, const double *y,
                                    const TerminalArrays<4> &m, Work<W> &)
        {
            if (team.lane == 0)
            {
                for (int e = 0; e < 16; ++e) m.hessian[e] = 0.0;
                m.gradient[3] = 0.0;
                for (int i = 0; i < 3; ++i)
                {
                    const double residual = terminalScale(i) * y[i] - terminalTarget(i);
                    m.gradient[i] = terminalScale(i) * residual;
                    m.hessian[i * 4 + i] = terminalScale(i) * terminalScale(i);
                }
            }
        }
    };
} // namespace sre::astrodynamics
