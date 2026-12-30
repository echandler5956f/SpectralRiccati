#pragma once

#include "sre/linalg/packed.hpp"
#include "sre/runtime/load_batches.hpp"
#include "sre/sqp/sqp_storage.hpp"
#include "sre/team/team.cuh"

namespace sre
{
    // ControlStep recovers nodal control increments from the reduced state-costate step and cached regularized control
    // inverse. Feasibility restoration omits the original cost gradient and cross-curvature blocks.
    template <int N, int M, class K>
    struct ControlStep
    {
        SqpState<N, M, K> state;

        template <int W>
        struct Work
        {
            TeamArray<double, M, W> stationarity;
            SRE_HD explicit Work(TeamArena<W> &arena) : stationarity(arena) {}
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int i, Work<W> &work) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const long s = a.stages;
            const bool restoration = state.control.restoring[b];
            const auto z = a.pair_states.at(b, s, i);
            const auto jacobian = a.control_jacobians.at(b, s, i), cross = a.cross_hessians.at(b, s, i);
            const auto nu = a.costates.at(b, s, i);
            const auto inverse = a.inverse_control_hessians.at(b, s, i);
            double *stationarity = work.stationarity.data();
            team.template forEach<M>(
                [&](int c)
                {
                    double sum = restoration ? 0.0 : a.control_gradients(b, c, s, i);
                    forBatches(N,
                               [&](int r)
                               {
                                   sum += jacobian[r * M + c] * (nu[r] + double(z[N + r])) +
                                          (restoration ? 0.0 : cross[r * M + c] * double(z[r]));
                               });
                    stationarity[c] = sum;
                });
            team.sync();
            team.template forEach<M>(
                [&](int r)
                {
                    double value = 0;
                    forBatches(M, [&](int c) { value -= inverse[r * M + c] * stationarity[c]; });
                    a.control_steps(b, r, s, i) = value;
                });
            team.sync();
        }
    };

    template <int N, int M, class K>
    struct TerminalStep
    {
        SqpState<N, M, K> state;

        template <int W>
        struct Work
        {
            TeamArray<double, N, W> step;
            SRE_HD explicit Work(TeamArena<W> &arena) : step(arena) {}
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int, Work<W> &work) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const double *hessian = a.terminal_hessians.at(b);
            double *step = work.step.data();
            team.template forEach<N>(
                [&](int c)
                {
                    step[c] = a.horizons[b] * double(a.solution(b, c, a.stages, 0));
                    a.terminal_steps(b, c) = step[c];
                });
            team.sync();
            team.template forEach<N>(
                [&](int r)
                {
                    double sum = 0;
                    forBatches(N, [&](int c) { sum += hessian[packedIndex<N>(r, c)] * step[c]; });
                    a.terminal_targets(b, r) = sum + a.terminal_gradients(b, r);
                });
            team.sync();
        }
    };

    template <int N, int M, class K>
    struct StepNodes
    {
        SqpState<N, M, K> state;

        SRE_DEVICE void operator()(int b, int i, double *terms) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const long s = a.stages;
            const auto z = a.pair_states.at(b, s, i);
            double slope = 0, costate = 0;
            for (int c = 0; c < N; ++c)
            {
                slope += a.state_gradients(b, c, s, i) * double(z[c]);
                const double nu = a.costates(b, c, s, i) + double(z[N + c]);
                costate += nu * nu;
            }
            for (int c = 0; c < M; ++c) slope += a.control_gradients(b, c, s, i) * a.control_steps(b, c, s, i);
            terms[0] = a.horizons[b] * state.weights[i] * slope;
            terms[1] = state.weights[i] * costate;
        }
    };
} // namespace sre
