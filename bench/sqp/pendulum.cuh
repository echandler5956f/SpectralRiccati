#pragma once

#include "sre/problem/stage_model.hpp"

#include <cmath>

namespace sre::bench
{
    // Pendulum defines a damped torque-driven benchmark with exact Lagrangian Hessians. Swinging up from theta = pi
    // introduces indefinite state curvature that exercises inertia regularization and backtracking line search.
    struct Pendulum
    {
        static constexpr int State = 2;
        static constexpr int Control = 1;

        struct Data
        {
            double damping;
            double discount;
            double horizon;
            const double *nodes;
        };

        static constexpr double kAngleWeight = 2.0;
        static constexpr double kSpeedWeight = 2.0;
        static constexpr double kTorqueWeight = 0.08;
        static constexpr double kTerminalWeight = 5.0;

        template <int W>
        struct Work
        {
            SRE_HD explicit Work(TeamArena<W> &) {}
        };

        template <class Real>
        SRE_HD static Real discount(const Data &d, int i)
        {
            return exp(Real(-d.discount * d.nodes[i] * d.horizon));
        }

        template <class Real>
        SRE_HD static StageValue<2, Real> evaluate(const Data &d, int, int i, const Vector<Real, 2> &x,
                                                   const Vector<Real, 1> &u)
        {
            const Real theta = x(0, 0), speed = x(1, 0), torque = u(0, 0);
            StageValue<2, Real> value;
            value.dynamics(0, 0) = speed;
            value.dynamics(1, 0) = sin(theta) - Real(d.damping) * speed + torque;
            value.cost =
                discount<Real>(d, i) * (Real(kAngleWeight) * (Real(1) - cos(theta)) +
                                        Real(kSpeedWeight) * speed * speed + Real(kTorqueWeight) * torque * torque);
            return value;
        }

        template <int W>
        SRE_HD static void linearize(const Team<W> &team, const Data &d, int b, int i, int, const double *x,
                                     const double *u, const double *costate, const StageArrays<2, 1> &m, Work<W> &)
        {
            if (team.lane == 0)
            {
                const double e = discount<double>(d, i), sine = sin(x[0]), cosine = cos(x[0]);
                const StageValue<2, double> value =
                    evaluate<double>(d, b, i, Vector<double, 2>{{x[0], x[1]}}, Vector<double, 1>{{u[0]}});
                m.dynamics[0] = value.dynamics(0, 0);
                m.dynamics[1] = value.dynamics(1, 0);
                const double jacobian[4] = {0.0, 1.0, cosine, -d.damping};
                for (int k = 0; k < 4; ++k) m.state_jacobian[k] = jacobian[k];
                m.control_jacobian[0] = 0.0;
                m.control_jacobian[1] = 1.0;
                m.state_hessian[0] = e * kAngleWeight * cosine - costate[1] * sine;
                m.state_hessian[1] = m.state_hessian[2] = 0.0;
                m.state_hessian[3] = e * 2.0 * kSpeedWeight;
                m.control_hessian[0] = e * 2.0 * kTorqueWeight;
                m.cross_hessian[0] = m.cross_hessian[1] = 0.0;
                m.state_gradient[0] = e * kAngleWeight * sine;
                m.state_gradient[1] = e * 2.0 * kSpeedWeight * x[1];
                m.control_gradient[0] = e * 2.0 * kTorqueWeight * u[0];
            }
            team.sync();
        }

        template <class Real>
        SRE_HD static Real terminalCost(const Data &, int, const Vector<Real, 2> &x)
        {
            return Real(kTerminalWeight) * (x(0, 0) * x(0, 0) + x(1, 0) * x(1, 0));
        }
        template <int W>
        SRE_HD static void terminal(const Team<W> &team, const Data &, int, int, const double *x,
                                    const TerminalArrays<2> &m, Work<W> &)
        {
            if (team.lane == 0)
            {
                m.gradient[0] = 2.0 * kTerminalWeight * x[0];
                m.gradient[1] = 2.0 * kTerminalWeight * x[1];
                m.hessian[0] = m.hessian[3] = 2.0 * kTerminalWeight;
                m.hessian[1] = m.hessian[2] = 0.0;
            }
            team.sync();
        }
    };
} // namespace sre::bench
