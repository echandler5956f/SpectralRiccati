#pragma once

#include "sre/legendre/legendre_constants.hpp"
#include "sre/riccati/return_path.cuh"
#include "sre/riccati/spectral_riccati.cuh"

namespace sre
{
    // SpectralRiccatiProblem holds the time-invariant problem data of Algorithm 1, with the Hamiltonian stored in
    // symmetric form -H J.
    template <class Real>
    struct SpectralRiccatiProblem
    {
        int modes;
        Real tau;
        const Real *hamiltonian, *terminal_hessian;

        SRE_HD Real tau_zeta(int k) const { return tau * integrationWeight<Real>(k); }
    };

    template <class Real, int Size>
    struct ModalBlocks
    {
        Real *data;
        SRE_HD Real *operator[](int k) const { return data + k * Size; }
    };

    template <class Real, int N>
    struct SpectralRiccatiFactors
    {
        // Each degree stores the symmetric matrices -H_breve_k J of (18) and J G_k of (25).
        ModalBlocks<Real, 4 * N * N> effective, return_paths;
        Real *value_hessian;
    };

    template <class Real, int N>
    struct SpectralRiccatiRightHandSide
    {
        const Real *initial_state, *terminal_gradient;
        ModalBlocks<const Real, 2 * N> forcing;
    };

    template <class Real, int N>
    struct SpectralRiccatiSolution
    {
        ModalBlocks<Real, 2 * N> rates, states;
        Real *value_gradient;
        ModalBlocks<Real, 2 * N> effective_forcing;
    };

    // Since J^2 = -I, the symmetric matrices -H J and J G apply H and G through H x = (-H J) J x and G x = -J (J G) x.
    template <int N, class Real, int W>
    SRE_HD void teamApplyHamiltonian(const Team<W> &team, const Real *hamiltonian, const Real *x, Real *y, Real alpha,
                                     Real beta)
    {
        team.template forEach<2 * N>(
            [&](int r)
            {
                const Real *row = hamiltonian + r * 2 * N;
                Real sum = 0;
                for (int c = 0; c < N; ++c) sum += row[c] * x[N + c] - row[N + c] * x[c];
                y[r] = alpha * sum + (beta == Real(0) ? Real(0) : beta * y[r]);
            });
        team.sync();
    }
    template <int N, class Real, int W>
    SRE_HD void teamApplyReturnPath(const Team<W> &team, const Real *path, const Real *x, Real *y)
    {
        team.template forEach<2 * N>(
            [&](int r)
            {
                const Real *row = path + (r < N ? r + N : r - N) * 2 * N;
                Real sum = 0;
                for (int c = 0; c < 2 * N; ++c) sum += row[c] * x[c];
                y[r] = r < N ? -sum : sum;
            });
        team.sync();
    }

    // Algorithm 1 (lines 1-4) condenses the modes of a time-invariant problem downward in degree, storing the
    // effective Hamiltonians of (18) and return-path matrices of (25). Closing mode zero in valueHessian forms P_0 in
    // (27) and solves the collocation KKT system exactly in linear complexity by Theorem 2.
    template <int N, class Step, class Real, int W>
    SRE_HD void factorSpectralRiccati(const Team<W> &team, const SpectralRiccatiProblem<Real> &problem, Step &step,
                                      const SpectralRiccatiFactors<Real, N> &factors)
    {
        using Square = TeamTile<Real, 2 * N, 2 * N, W>;
        for (int k = problem.modes - 1; k >= 0; --k)
        {
            const Square path{factors.return_paths[k]};
            if (k + 1 < problem.modes)
                teamReturnPath(team, problem.tau_zeta(k + 1) * problem.tau_zeta(k + 1),
                               Square{factors.effective[k + 1]}, path);
            else
            {
                teamZeroInPass(team, path);
                team.sync();
            }
            if (k == 0)
            {
                teamCloseReturnPath(team, problem.tau, path);
                teamAddScaledInPass(team, path.quadrant(0, 0), -problem.tau,
                                    TeamTile<const Real, N, N, W>{problem.terminal_hessian});
                team.sync();
            }
            step.apply(team, {problem.hamiltonian}, path, {factors.effective[k]});
        }
    }

    // Algorithm 1 (line 5) closes the value Hessian P_0 in (27) from the quadrants of -H_breve_0 J.
    template <int N, class Real, int W>
    SRE_HD void valueHessian(const Team<W> &team, const SpectralRiccatiProblem<Real> &problem,
                             const SpectralRiccatiFactors<Real, N> &factors)
    {
        const Tile<const Real, 2 * N, 2 * N> effective{factors.effective[0]};
        const Real *terminal_hessian = problem.terminal_hessian;
        team.template forEach<N * N>(
            [&](int e)
            {
                const int r = e / N, c = e % N;
                Real sum = effective(N + r, N + c);
                for (int k = 0; k < N; ++k)
                {
                    sum -= terminal_hessian[r * N + k] * effective(k, N + c) +
                           effective(N + r, k) * terminal_hessian[k * N + c];
                    for (int l = 0; l < N; ++l)
                        sum += terminal_hessian[r * N + k] * effective(k, l) * terminal_hessian[l * N + c];
                }
                factors.value_hessian[e] = terminal_hessian[e] + problem.tau * sum;
            });
        team.sync();
    }

    // Algorithm 1 (lines 6-8) sweeps effective forcing downward by (28), borrowing solution.rates as scratch before
    // sweepRates fills it.
    template <int N, class Real, int W>
    SRE_HD void condenseForcing(const Team<W> &team, const SpectralRiccatiProblem<Real> &problem,
                                const SpectralRiccatiFactors<Real, N> &factors,
                                const SpectralRiccatiRightHandSide<Real, N> &rhs,
                                const SpectralRiccatiSolution<Real, N> &solution)
    {
        for (int k = problem.modes - 1; k >= 0; --k)
        {
            Real *returned = solution.rates[k];
            teamApplyReturnPath<N>(team, factors.return_paths[k], rhs.forcing[k], returned);
            if (k + 1 < problem.modes)
            {
                team.template forEach<2 * N>(
                    [&](int e) { returned[e] += problem.tau_zeta(k + 1) * solution.effective_forcing[k + 1][e]; });
                team.sync();
            }
            teamCopy<2 * N>(team, rhs.forcing[k], solution.effective_forcing[k]);
            teamApplyHamiltonian<N>(team, factors.effective[k], returned, solution.effective_forcing[k], Real(-1),
                                    Real(1));
        }
    }

    // Algorithm 1 (line 9) closes the horizon value gradient p_0 in (29).
    template <int N, class Real, int W>
    SRE_HD void closeValueGradient(const Team<W> &team, const SpectralRiccatiProblem<Real> &problem,
                                   const SpectralRiccatiFactors<Real, N> &factors,
                                   const SpectralRiccatiRightHandSide<Real, N> &rhs,
                                   const SpectralRiccatiSolution<Real, N> &solution)
    {
        Real *pair = solution.states[0], *rate = solution.rates[0];
        team.template forEach<2 * N>([&](int e) { pair[e] = e < N ? Real(0) : rhs.terminal_gradient[e - N]; });
        team.sync();
        teamCopy<2 * N>(team, solution.effective_forcing[0], rate);
        teamApplyHamiltonian<N>(team, factors.effective[0], pair, rate, Real(1), Real(1));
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

    // Algorithm 1 (lines 10-11) sweeps rates upward by (23), staging interface pairs y_k in solution.states before
    // recoverStates forms z_k in place by (24).
    template <int N, class Real, int W>
    SRE_HD void sweepRates(const Team<W> &team, const SpectralRiccatiProblem<Real> &problem,
                           const SpectralRiccatiFactors<Real, N> &factors,
                           const SpectralRiccatiRightHandSide<Real, N> &rhs,
                           const SpectralRiccatiSolution<Real, N> &solution)
    {
        const ModalBlocks<Real, 2 * N> pairs = solution.states;
        team.template forEach<2 * N>(
            [&](int e)
            { pairs[0][e] = boundaryPair<N>(problem.terminal_hessian, rhs.terminal_gradient, rhs.initial_state, e); });
        team.sync();
        for (int k = 0; k < problem.modes; ++k)
        {
            teamCopy<2 * N>(team, solution.effective_forcing[k], solution.rates[k]);
            teamApplyHamiltonian<N>(team, factors.effective[k], pairs[k], solution.rates[k], Real(1), Real(1));
            if (k + 1 < problem.modes)
            {
                team.template forEach<2 * N>([&](int e)
                                             { pairs[k + 1][e] = problem.tau_zeta(k + 1) * solution.rates[k][e]; });
                team.sync();
            }
        }
    }

    // Algorithm 1 (lines 12-13) recovers modal phase-space trajectories z_k in place from the swept rates by (24).
    template <int N, class Real, int W>
    SRE_HD void recoverStates(const Team<W> &team, const SpectralRiccatiProblem<Real> &problem,
                              const SpectralRiccatiFactors<Real, N> &factors,
                              const SpectralRiccatiRightHandSide<Real, N> &rhs,
                              const SpectralRiccatiSolution<Real, N> &solution)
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
                [&](int e) { solution.states[k][e] -= problem.tau_zeta(k + 1) * solution.rates[k + 1][e]; });
        team.sync();
    }

    // Algorithm 1 (lines 6-13) solves for a right-hand side from the downward factorization, sweeping effective forcing
    // by (28)-(29) before recovering modal rates and phase-space trajectories upward through (23)-(24).
    template <int N, class Real, int W>
    SRE_HD void solveSpectralRiccati(const Team<W> &team, const SpectralRiccatiProblem<Real> &problem,
                                     const SpectralRiccatiFactors<Real, N> &factors,
                                     const SpectralRiccatiRightHandSide<Real, N> &rhs,
                                     const SpectralRiccatiSolution<Real, N> &solution)
    {
        condenseForcing(team, problem, factors, rhs, solution);
        closeValueGradient(team, problem, factors, rhs, solution);
        sweepRates(team, problem, factors, rhs, solution);
        recoverStates(team, problem, factors, rhs, solution);
    }
} // namespace sre
