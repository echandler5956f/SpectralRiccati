#pragma once

#include "sre/chain/chain_steps.cuh"
#include "sre/legendre/legendre_constants.hpp"

namespace sre
{
    template <class Real>
    struct ChainProblem
    {
        int modes;
        Real tau;
        const Real *hamiltonian, *terminal_hessian;

        SRE_HD Real coupling(int k) const { return tau * integrationWeight<Real>(k); }
    };

    template <class Real, int Size>
    struct ModalBlocks
    {
        Real *data;
        SRE_HD Real *operator[](int k) const { return data + k * Size; }
    };

    template <class Real, int N>
    struct ChainFactors
    {
        ModalBlocks<Real, HamiltonianSize<N>> effective_hamiltonians, return_paths;
        Real *value_hessian;
    };

    template <class Real, int N>
    struct ChainRightHandSide
    {
        const Real *initial_state, *terminal_gradient;
        ModalBlocks<const Real, 2 * N> forcing;
    };

    template <class Real, int N>
    struct ChainSolution
    {
        ModalBlocks<Real, 2 * N> rates, states;
        Real *value_gradient;
        ModalBlocks<Real, 2 * N> effective_forcing;
    };

    // Algorithm 1 condenses a time-invariant Legendre chain downward in degree, storing the effective Hamiltonians of
    // (18) and return-path matrices of (25). Closing mode zero in valueHessian forms P_0 in (27) and solves the
    // collocation KKT system exactly in linear complexity by Theorem 2.
    template <class Step, int N, class Real, int W>
    SRE_HD void factorChain(const Team<W> &team, const ChainProblem<Real> &problem,
                            typename Step::template Work<Real, N, W> &work, const ChainFactors<Real, N> &factors)
    {
        for (int k = problem.modes - 1; k >= 0; --k)
        {
            const Real *above = k + 1 < problem.modes ? factors.effective_hamiltonians[k + 1] : nullptr;
            teamReturnPath<N>(team, above, problem.coupling(k + 1), problem.tau, k == 0, problem.terminal_hessian,
                              factors.return_paths[k]);
            Step::apply(team, HamiltonianView<N, const Real, W>{{problem.hamiltonian}},
                        DenseReturnPath<N, Real, W>{{{factors.return_paths[k]}}}, work,
                        HamiltonianView<N, Real, W>{{factors.effective_hamiltonians[k]}});
        }
    }

    template <int N, class Real, int W>
    SRE_HD void valueHessian(const Team<W> &team, const ChainProblem<Real> &problem,
                             const ChainFactors<Real, N> &factors)
    {
        const Real *drift = factors.effective_hamiltonians[0], *authority = authorityBlock<N>(drift),
                   *curvature = curvatureBlock<N>(drift), *terminal_hessian = problem.terminal_hessian;
        team.template forEach<N * N>(
            [&](int e)
            {
                const int r = e / N, c = e % N;
                Real sum = curvature[e];
                for (int k = 0; k < N; ++k)
                {
                    sum +=
                        drift[k * N + r] * terminal_hessian[k * N + c] + terminal_hessian[r * N + k] * drift[k * N + c];
                    for (int l = 0; l < N; ++l)
                        sum -= terminal_hessian[r * N + k] * authority[k * N + l] * terminal_hessian[l * N + c];
                }
                factors.value_hessian[e] = terminal_hessian[e] + problem.tau * sum;
            });
        team.sync();
    }

    // Sweeping effective forcing downward by (28) borrows solution.rates as scratch before sweepRates fills it.
    template <int N, class Real, int W>
    SRE_HD void condenseForcing(const Team<W> &team, const ChainProblem<Real> &problem,
                                const ChainFactors<Real, N> &factors, const ChainRightHandSide<Real, N> &rhs,
                                const ChainSolution<Real, N> &solution)
    {
        for (int k = problem.modes - 1; k >= 0; --k)
        {
            Real *returned = solution.rates[k];
            teamApplyHamiltonian<N>(team, factors.return_paths[k], rhs.forcing[k], returned);
            if (k + 1 < problem.modes)
            {
                team.template forEach<2 * N>(
                    [&](int e) { returned[e] += problem.coupling(k + 1) * solution.effective_forcing[k + 1][e]; });
                team.sync();
            }
            teamCopy<2 * N>(team, rhs.forcing[k], solution.effective_forcing[k]);
            teamApplyHamiltonian<N>(team, factors.effective_hamiltonians[k], returned, solution.effective_forcing[k],
                                    Real(-1), Real(1));
        }
    }

    template <int N, class Real, int W>
    SRE_HD void closeValueGradient(const Team<W> &team, const ChainProblem<Real> &problem,
                                   const ChainFactors<Real, N> &factors, const ChainRightHandSide<Real, N> &rhs,
                                   const ChainSolution<Real, N> &solution)
    {
        Real *pair = solution.states[0], *rate = solution.rates[0];
        team.template forEach<2 * N>([&](int e) { pair[e] = e < N ? Real(0) : rhs.terminal_gradient[e - N]; });
        team.sync();
        teamCopy<2 * N>(team, solution.effective_forcing[0], rate);
        teamApplyHamiltonian<N>(team, factors.effective_hamiltonians[0], pair, rate, Real(1), Real(1));
        team.template forEach<N>(
            [&](int r)
            {
                Real sum = -rate[N + r];
                for (int c = 0; c < N; ++c) sum += problem.terminal_hessian[r * N + c] * rate[c];
                solution.value_gradient[r] = rhs.terminal_gradient[r] + problem.tau * sum;
            });
        team.sync();
    }

    template <int N, class Real>
    SRE_HD Real boundaryPair(const Real *hessian, const Real *gradient, const Real *initial_state, int e)
    {
        if (e < N) return initial_state[e];
        Real costate = gradient[e - N];
        for (int c = 0; c < N; ++c) costate += hessian[(e - N) * N + c] * initial_state[c];
        return costate;
    }

    // The upward pass (23) stages interface pairs y_k in solution.states before recoverStates forms z_k in place
    // by (24).
    template <int N, class Real, int W>
    SRE_HD void sweepRates(const Team<W> &team, const ChainProblem<Real> &problem, const ChainFactors<Real, N> &factors,
                           const ChainRightHandSide<Real, N> &rhs, const ChainSolution<Real, N> &solution)
    {
        const ModalBlocks<Real, 2 * N> pairs = solution.states;
        team.template forEach<2 * N>(
            [&](int e)
            { pairs[0][e] = boundaryPair<N>(problem.terminal_hessian, rhs.terminal_gradient, rhs.initial_state, e); });
        team.sync();
        for (int k = 0; k < problem.modes; ++k)
        {
            teamCopy<2 * N>(team, solution.effective_forcing[k], solution.rates[k]);
            teamApplyHamiltonian<N>(team, factors.effective_hamiltonians[k], pairs[k], solution.rates[k], Real(1),
                                    Real(1));
            if (k + 1 < problem.modes)
            {
                team.template forEach<2 * N>([&](int e)
                                             { pairs[k + 1][e] = problem.coupling(k + 1) * solution.rates[k][e]; });
                team.sync();
            }
        }
    }

    template <int N, class Real, int W>
    SRE_HD void recoverStates(const Team<W> &team, const ChainProblem<Real> &problem,
                              const ChainFactors<Real, N> &factors, const ChainRightHandSide<Real, N> &rhs,
                              const ChainSolution<Real, N> &solution)
    {
        team.template forEach<2 * N>(
            [&](int e)
            {
                const Real pair = boundaryPair<N>(factors.value_hessian, solution.value_gradient, rhs.initial_state, e);
                solution.states[0][e] = pair + Real(0.5) * problem.tau * solution.rates[0][e];
            });
        team.sync();
        for (int k = 0; k + 1 < problem.modes; ++k)
            team.template forEach<2 * N>(
                [&](int e) { solution.states[k][e] -= problem.coupling(k + 1) * solution.rates[k + 1][e]; });
        team.sync();
    }

    // Given a factored chain, solveChain sweeps effective forcing downward by (28) and closes the horizon value
    // gradient p_0 in (29). An upward pass through (23) and (24) then recovers the modal rates and phase-space modes.
    template <int N, class Real, int W>
    SRE_HD void solveChain(const Team<W> &team, const ChainProblem<Real> &problem, const ChainFactors<Real, N> &factors,
                           const ChainRightHandSide<Real, N> &rhs, const ChainSolution<Real, N> &solution)
    {
        condenseForcing(team, problem, factors, rhs, solution);
        closeValueGradient(team, problem, factors, rhs, solution);
        sweepRates(team, problem, factors, rhs, solution);
        recoverStates(team, problem, factors, rhs, solution);
    }
} // namespace sre
