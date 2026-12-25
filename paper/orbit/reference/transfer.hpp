#pragma once

#include "quad.hpp"

#include <array>
#include <cmath>
#include <cstddef>

namespace shooting
{
    namespace odeint = boost::numeric::odeint;

    // Pontryagin's minimum principle governs the Section VIII-A orbital transfer in (57) with state r, v_r, v_t,
    // and theta. Because polar angle theta is cyclic and free at T = 12000, its costate vanishes identically.
    // Minimizing the Hamiltonian aligns cos u and sin u with w - a p_t and -a p_v.
    template <class Real>
    struct Transfer
    {
        using State = std::array<Real, 8>;
        using Costates = std::array<Real, 3>;

        const Real horizon = Real(12000), thrust = Real(5) / Real(100000), weight = Real(1) / Real(10) / Real(12000);
        const Real root_six = []
        {
            using std::sqrt;
            return sqrt(Real(6));
        }();

        void operator()(const State &y, State &rate, const Real &) const
        {
            using std::sqrt;
            const Real &r = y[0], &vr = y[1], &vt = y[2], &pr = y[3], &pv = y[4], &pt = y[5];
            const Real inverse = Real(1) / r, spin = vt * inverse;
            const Real c = weight - thrust * pt, s = -thrust * pv, length = sqrt(c * c + s * s);
            const Real cosine = c / length, sine = s / length;
            rate[0] = vr;
            rate[1] = vt * spin - inverse * inverse + thrust * sine;
            rate[2] = -vr * spin + thrust * cosine;
            rate[3] = pv * (spin * spin - Real(2) * inverse * inverse * inverse) - pt * vr * spin * inverse;
            rate[4] = -pr + pt * spin;
            rate[5] = Real(-2) * pv * spin + pt * vr * inverse;
            // Rewriting 1 - cos u as sin^2 u / (1 + cos u) avoids subtractive cancellation near u = 0.
            rate[6] = weight * sine * sine / (Real(1) + cosine);
            rate[7] = spin;
        }

        State integrate(const Costates &p, const Real &tolerance, bool extrapolation, std::size_t &steps) const
        {
            State y = {Real(1), Real(0), Real(1), p[0], p[1], p[2], Real(0), Real(0)};
            const Real first_step = Real(1) / Real(100);
            if (extrapolation)
            {
                odeint::bulirsch_stoer<State, Real, State, Real> stepper(tolerance, tolerance, Real(1), Real(1));
                steps = odeint::integrate_adaptive(stepper, *this, y, Real(0), horizon, first_step);
            }
            else
            {
                using Stepper = odeint::runge_kutta_fehlberg78<State, Real, State, Real>;
                steps = odeint::integrate_adaptive(odeint::make_controlled<Stepper>(tolerance, tolerance), *this, y,
                                                   Real(0), horizon, first_step);
            }
            return y;
        }

        Costates residual(const State &y, const Real &sigma) const
        {
            return {y[3] - sigma * (y[0] / Real(6) - Real(1)) / Real(6), y[4] - sigma * y[1],
                    y[5] - sigma * root_six * (root_six * y[2] - Real(1))};
        }
        Real objective(const State &y) const
        {
            const Real a = y[0] / Real(6) - Real(1), b = y[1], c = root_six * y[2] - Real(1);
            return (a * a + b * b + c * c) / Real(2) + y[6];
        }
    };
} // namespace shooting
