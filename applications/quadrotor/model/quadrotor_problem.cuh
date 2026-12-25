#pragma once

#include "tracking_cost.cuh"

#include "sre/problem/stage_model.hpp"

namespace sre::quadrotor
{
    // QuadrotorTracking forms the Gauss-Newton stage model of Section VIII-B. Forward-mode Jets differentiate the
    // rigid-body dynamics and tracking residual in parallel across warp lanes or SIMD registers. The state Hessian
    // uses J^T W J while the softplus barrier uses its exact second derivative.
    struct QuadrotorTracking
    {
        static constexpr int State = StateSize;
        static constexpr int Control = ControlSize;

        struct Data
        {
            const Constants *constants;
            const double *reference_states;
            const double *reference_controls;
            const double *boundary_states;
            int stages;
        };

        SRE_HD static void references(const Data &d, int b, int i, double *x_reference, double *u_reference)
        {
            const long s = d.stages;
            for (int c = 0; c < StateSize; ++c) x_reference[c] = d.reference_states[(long(b) * StateSize + c) * s + i];
            for (int c = 0; c < ControlSize; ++c)
                u_reference[c] = d.reference_controls[(long(b) * ControlSize + c) * s + i];
        }

        template <int W>
        using Work = TrackingWork<W>;

        template <int W>
        SRE_HD static void linearize(const Team<W> &team, const Data &d, int b, int i, int, const double *x,
                                     const double *u, const double *, const StageArrays<14, 4> &m, Work<W> &w)
        {
            const Constants &c = *d.constants;
            linearizeDynamics(team, c, x, u, m);
            double x_reference[StateSize], u_reference[ControlSize];
            references(d, b, i, x_reference, u_reference);
            teamTrackingModel(team, x, x_reference, c.state_weight, m.state_hessian, m.state_gradient, w);
            if (team.lane == 0) controlModel(c, u, u_reference, m.control_hessian, m.control_gradient);
            team.template forEach<StateSize * ControlSize>([&](int e) { m.cross_hessian[e] = 0.0; });
        }

        // Multi-lane GPU teams evaluate one directional derivative per lane, whereas single-lane CPU teams pack all
        // Directions partials into one contiguous Jet so compiler auto-vectorization fills SIMD registers.
        template <int W>
        SRE_HD static void linearizeDynamics(const Team<W> &team, const Constants &c, const double *x, const double *u,
                                             const StageArrays<14, 4> &m)
        {
            constexpr int Directions = StateSize + ControlSize;
            constexpr int Together = Team<W>::Width == 1 ? Directions : 1;
            using Derivatives = Jet<Together>;
            team.forRange(0, Directions / Together,
                          [&](int group)
                          {
                              const int first = group * Together;
                              Derivatives state[StateSize], control[ControlSize], rate[StateSize];
                              for (int e = 0; e < StateSize; ++e) state[e] = Derivatives(x[e]);
                              for (int k = 0; k < ControlSize; ++k) control[k] = Derivatives(u[k]);
                              for (int l = 0; l < Together; ++l)
                                  if (first + l < StateSize) state[first + l].d[l] = 1.0;
                                  else control[first + l - StateSize].d[l] = 1.0;
                              dynamics(c, state, control, rate);
                              for (int r = 0; r < StateSize; ++r)
                                  for (int l = 0; l < Together; ++l)
                                  {
                                      const int direction = first + l;
                                      if (direction < StateSize)
                                          m.state_jacobian[r * StateSize + direction] = rate[r].d[l];
                                      else m.control_jacobian[r * ControlSize + direction - StateSize] = rate[r].d[l];
                                  }
                              if (group == 0)
                                  for (int r = 0; r < StateSize; ++r) m.dynamics[r] = rate[r].a;
                          });
        }

        template <class Real>
        SRE_HD static StageValue<14, Real> evaluate(const Data &d, int b, int i, const Vector<Real, 14> &x,
                                                    const Vector<Real, 4> &u)
        {
            const Constants &c = *d.constants;
            StageValue<14, Real> out;
            dynamics(c, x.entries, u.entries, out.dynamics.entries);
            double x_reference[StateSize], u_reference[ControlSize];
            references(d, b, i, x_reference, u_reference);
            out.cost = trackingCost(x.entries, x_reference, c.state_weight) + controlCost(c, u.entries, u_reference);
            return out;
        }

        template <class Real>
        SRE_HD static Real terminalCost(const Data &d, int b, const Vector<Real, 14> &x)
        {
            return trackingCost(x.entries, d.boundary_states + long(b) * StateSize, d.constants->boundary_weight);
        }
        template <int W>
        SRE_HD static void terminal(const Team<W> &team, const Data &d, int b, int, const double *x,
                                    const TerminalArrays<14> &m, Work<W> &w)
        {
            const double *boundary = d.boundary_states + long(b) * StateSize, *weight = d.constants->boundary_weight;
            teamTrackingModel(team, x, boundary, weight, m.hessian, m.gradient, w);
        }
    };
} // namespace sre::quadrotor
