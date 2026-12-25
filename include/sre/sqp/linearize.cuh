#pragma once

#include "sre/legendre/legendre_constants.hpp"
#include "sre/problem/stage_model.hpp"
#include "sre/sqp/sqp_storage.hpp"
#include "sre/team/team_fields.cuh"
#include "sre/team/team_linalg.cuh"

namespace sre
{
    // Unshifted derivatives and stationarity residuals are cached once per step so EliminateControls can test multiple
    // Hessian shifts without re-evaluating the model.
    template <IsOptimalControlProblem P, class K>
    struct LinearizeNodes
    {
        static constexpr int N = P::State, M = P::Control, Terms = SqpArrays<N, M, K>::NodeTerms;
        typename P::Data data;
        SqpState<N, M, K> state;

        template <int W>
        struct Work
        {
            TeamArray<double, N, W> x, nu, costate_residual;
            TeamArray<double, M, W> u, control_residual;
            StageWork<N, M, W> model;
            typename P::template Work<W> problem;
            SRE_HD explicit Work(TeamArena<W> &arena)
                : x(arena), nu(arena), costate_residual(arena), u(arena), control_residual(arena), model(arena),
                  problem(arena)
            {
            }
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int i, Work<W> &w) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const long s = a.stages;
            double *x = w.x.data(), *u = w.u.data(), *nu = w.nu.data();
            teamLoad(team, a.states.at(b, s, i), x);
            teamLoad(team, a.controls.at(b, s, i), u);
            teamLoad(team, a.costates.at(b, s, i), nu);
            const StageArrays<N, M> m = w.model.arrays();
            P::linearize(team, data, state.first + b, i, state.control.results.iterations[b], x, u, nu, m, w.problem);
            team.sync();

            double *control_residual = w.control_residual.data(), *costate_residual = w.costate_residual.data();
            teamCopy<M>(team, m.control_gradient, control_residual);
            teamMultiply<M, N, 1, true>(team, m.control_jacobian, nu, control_residual, 1.0, 1.0);
            team.template forEach<N>(
                [&](int r)
                {
                    costate_residual[r] = a.costate_rates(b, r, s, i) + m.state_gradient[r];
                    a.defects(b, r, s, i) = m.dynamics[r] - a.rates(b, r, s, i);
                });
            team.sync();
            teamMultiply<N, N, 1, true>(team, m.state_jacobian, nu, costate_residual, 1.0, 1.0);
            teamStore(team, m.state_jacobian, a.state_jacobians.at(b, s, i));
            teamStore(team, m.control_jacobian, a.control_jacobians.at(b, s, i));
            teamStore(team, m.state_hessian, a.state_hessians.at(b, s, i));
            teamStore(team, m.control_hessian, a.control_hessians.at(b, s, i));
            teamStore(team, m.cross_hessian, a.cross_hessians.at(b, s, i));
            teamStore(team, m.state_gradient, a.state_gradients.at(b, s, i));
            teamStore(team, m.control_gradient, a.control_gradients.at(b, s, i));
            teamStore(team, control_residual, a.control_residuals.at(b, s, i));
            teamStore(team, costate_residual, a.costate_residuals.at(b, s, i));
            if (team.lane == 0)
            {
                double control_sum = 0, costate_sum = 0, trace = 0, control_trace = 0;
                for (int c = 0; c < M; ++c) control_sum += control_residual[c] * control_residual[c];
                for (int c = 0; c < N; ++c) costate_sum += costate_residual[c] * costate_residual[c];
                for (int c = 0; c < N; ++c) trace += m.state_hessian[c * N + c];
                for (int c = 0; c < M; ++c) control_trace += m.control_hessian[c * M + c];
                const auto terms = a.node_terms.at(b, s, i);
                terms[0] = 2 * state.weights[i] * control_sum;
                terms[1] = 2 * state.weights[i] * costate_sum;
                terms[2] = state.weights[i] * (fabs(trace) + fabs(control_trace)) / (N + M);
            }
            team.sync();
        }
    };

    template <int Count>
    struct NodeTerms
    {
        int stages;
        ItemField<const double, Count> terms;

        SRE_DEVICE void operator()(int b, int i, double *out) const
        {
            for (int k = 0; k < Count; ++k) out[k] = terms(b, k, stages, i);
        }
    };

    template <IsOptimalControlProblem P, class K>
    struct TerminalModels
    {
        static constexpr int N = P::State, M = P::Control;
        typename P::Data data;
        SqpState<N, M, K> state;

        template <int W>
        struct Work
        {
            TeamArray<double, N, W> x;
            TerminalWork<N, W> model;
            typename P::template Work<W> problem;
            SRE_HD explicit Work(TeamArena<W> &arena) : x(arena), model(arena), problem(arena) {}
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int, Work<W> &w) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const double *x_f = a.terminal_states.at(b), *nu_f = a.terminal_costates.at(b);
            double *anchor = a.anchors.at(b);
            teamCopy<N>(team, x_f, w.x.data());
            const TerminalArrays<N> m = w.model.arrays();
            P::terminal(team, data, state.first + b, state.control.results.iterations[b], w.x.data(), m, w.problem);
            team.sync();
            teamStoreSymmetric(team, Tile<const double, N, N>{m.hessian},
                               adjacentItem<TriangleSize<N>>(a.terminal_hessians.at(b)));
            team.template forEach<N>(
                [&](int r)
                {
                    a.terminal_gradients(b, r) = m.gradient[r];
                    anchor[r] = 0;
                    anchor[N + r] = m.gradient[r] - nu_f[r];
                });
            if (team.lane == 0)
            {
                double sum = 0;
                Vector<double, N> end;
                for (int r = 0; r < N; ++r)
                {
                    const double gap = m.gradient[r] - nu_f[r];
                    sum += gap * gap;
                    end(r, 0) = x_f[r];
                }
                a.terminal_stationarity[b] = sum;
                a.terminal_costs[b] = P::template terminalCost<double>(data, state.first + b, end);
            }
            team.sync();
        }
    };

    // Modal rate defects integrated through X in (8) measure the state-trajectory defect in (55) directly in Legendre
    // coordinates.
    template <int N>
    struct DefectModes
    {
        int stages;
        const double *horizons;
        const double *modes;

        SRE_DEVICE void operator()(int b, int k, double *terms) const
        {
            const long s = stages;
            const double tau = horizons[b];
            double sum = 0;
            for (int c = 0; c < N; ++c)
            {
                const double *field = modes + (long(b) * N + c) * s;
                const double value = integratedMode(field, k, s);
                sum += 2 * tau * tau * value * value;
                if (k == 0) sum += tau * tau * field[0] * field[0];
            }
            terms[0] = sum;
        }
    };
} // namespace sre
