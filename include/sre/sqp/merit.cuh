#pragma once

#include "sre/linalg/double_float_math.hpp"
#include "sre/linalg/matrix.hpp"
#include "sre/problem/stage_model.hpp"
#include "sre/sqp/sqp_storage.hpp"

namespace sre
{
    template <IsOptimalControlProblem P, class Real>
    SRE_DEVICE void meritTerms(const typename P::Data &data, int problem, int i, double weight,
                               const Vector<Real, P::State> &x, const Vector<Real, P::Control> &u,
                               const Vector<Real, P::State> &rate, double *terms)
    {
        const StageValue<P::State, Real> value = P::template evaluate<Real>(data, problem, i, x, u);
        const Vector<Real, P::State> defect = value.dynamics - rate;
        Real sum = 0;
        for (int c = 0; c < P::State; ++c) sum += defect(c, 0) * defect(c, 0);
        terms[0] = weight * double(value.cost);
        terms[1] = weight * double(sum);
    }

    template <IsOptimalControlProblem P, class K>
    struct MeritNodes
    {
        static constexpr int N = P::State, M = P::Control;
        typename P::Data data;
        SqpState<N, M, K> state;

        SRE_DEVICE void operator()(int b, int i, double *terms) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const long s = a.stages;
            meritTerms<P, double>(data, state.first + b, i, state.weights[i], loadVector<double>(a.states, b, s, i),
                                  loadVector<double>(a.controls, b, s, i), loadVector<double>(a.rates, b, s, i), terms);
        }
    };

    // Line-search trials evaluate dynamics and costs in DoubleFloat arithmetic.
    // Full FP64 transcendentals would dominate backtracking latency on throughput GPUs.
    // Single precision instead rounds small defects to 1e-7 ||f|| near convergence and distorts filter tests.
    template <IsOptimalControlProblem P, class K>
    struct TrialMeritNodes
    {
        static constexpr int N = P::State, M = P::Control;
        typename P::Data data;
        SqpState<N, M, K> state;

        SRE_DEVICE void operator()(int b, int i, double *terms) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const long s = a.stages;
            const double alpha = state.control.alphas[b];
            Vector<DoubleFloat, N> x, rate;
            Vector<DoubleFloat, M> u;
            for (int c = 0; c < N; ++c)
            {
                x(c, 0) = a.states(b, c, s, i) + alpha * double(a.pair_states(b, c, s, i));
                rate(c, 0) = a.rates(b, c, s, i) + alpha * double(a.pair_rates(b, c, s, i));
            }
            for (int c = 0; c < M; ++c) u(c, 0) = a.controls(b, c, s, i) + alpha * a.control_steps(b, c, s, i);
            meritTerms<P, DoubleFloat>(data, state.first + b, i, state.weights[i], x, u, rate, terms);
        }
    };
} // namespace sre
