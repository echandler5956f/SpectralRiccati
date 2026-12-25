#pragma once

#include "sre/linalg/matrix.hpp"
#include "sre/linalg/packed.hpp"
#include "sre/sqp/sqp_storage.hpp"

namespace sre
{
    // ControlStep recovers nodal control increments from the reduced state-costate step and cached regularized control
    // inverse. Feasibility restoration omits the original cost gradient and cross-curvature blocks.
    template <int N, int M, class K>
    struct ControlStep
    {
        SqpState<N, M, K> state;

        SRE_DEVICE void operator()(int b, int i) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const long s = a.stages;
            const bool restoration = state.control.restoring[b];
            const auto z = a.pair_states.at(b, s, i);
            const auto jacobian = a.control_jacobians.at(b, s, i), cross = a.cross_hessians.at(b, s, i);
            const auto nu = a.costates.at(b, s, i);
            const auto inverse = a.inverse_control_hessians.at(b, s, i);
            Vector<double, M> right_hand_side;
            for (int c = 0; c < M; ++c)
            {
                double sum = restoration ? 0.0 : a.control_gradients(b, c, s, i);
                for (int r = 0; r < N; ++r)
                    sum += jacobian[r * M + c] * (nu[r] + double(z[N + r])) +
                           (restoration ? 0.0 : cross[r * M + c] * double(z[r]));
                right_hand_side(c, 0) = sum;
            }
            for (int r = 0; r < M; ++r)
            {
                double value = 0;
                for (int c = 0; c < M; ++c) value -= inverse[r * M + c] * right_hand_side(c, 0);
                a.control_steps(b, r, s, i) = value;
            }
        }
    };

    template <int N, int M, class K>
    struct TerminalStep
    {
        SqpState<N, M, K> state;

        SRE_HD void operator()(int b) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            Vector<double, N> step;
            for (int c = 0; c < N; ++c) step(c, 0) = a.horizons[b] * double(a.solution(b, c, a.stages, 0));
            const Vector<double, N> target = loadSymmetric<double, N>(a.terminal_hessians.at(b), 1, 0) * step +
                                             loadVector<double, N>(a.terminal_gradients.at(b), 1, 0);
            storeVector(step, a.terminal_steps.at(b), 1, 0);
            storeVector(target, a.terminal_targets.at(b), 1, 0);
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
