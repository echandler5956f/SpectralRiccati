#pragma once

#include "sre/sqp/sqp_storage.hpp"

namespace sre
{
    // Feasibility restoration updates primal variables while leaving the original problem's costate multipliers intact.
    template <int N, int M, class K>
    struct Accept
    {
        SqpState<N, M, K> state;

        SRE_DEVICE void operator()(int b, int i) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const long s = a.stages;
            const double alpha = state.control.alphas[b];
            const bool restoring = state.control.restoring[b];
            for (int c = 0; c < N; ++c)
            {
                const long e = (long(b) * N + c) * s + i, dx = (long(b) * 2 * N + c) * s + i, dnu = dx + N * s;
                a.states.data[e] += alpha * double(a.pair_states.data[dx]);
                a.rates.data[e] += alpha * double(a.pair_rates.data[dx]);
                if (restoring) continue;
                a.costates.data[e] += alpha * double(a.pair_states.data[dnu]);
                a.costate_rates.data[e] += alpha * double(a.pair_rates.data[dnu]);
            }
            for (int c = 0; c < M; ++c) a.controls(b, c, s, i) += alpha * a.control_steps(b, c, s, i);
        }
    };
} // namespace sre
