#pragma once

#include "sre/collocation/collocation_operator.cuh"
#include "sre/krylov/fgmres.cuh"
#include "sre/lattice/lattice_phases.cuh"
#include "sre/mapping/mapping.hpp"
#include "sre/problem/stage_model.hpp"
#include "sre/sqp/accept.cuh"
#include "sre/sqp/eliminate.cuh"
#include "sre/sqp/iteration.cuh"
#include "sre/sqp/line_search.cuh"
#include "sre/sqp/linearize.cuh"
#include "sre/sqp/merit.cuh"
#include "sre/sqp/shift.cuh"
#include "sre/sqp/solve_tolerance.cuh"
#include "sre/sqp/step_recovery.cuh"
#include "sre/team/team_width.hpp"

namespace sre
{
    template <int N, int Rho, int Depth, class LatticeReal, class K>
    struct StepOperators
    {
        LatticePhases<N, Rho, Depth, LatticeReal, K> lattice;
        CollocationOperator<N, K> collocation;

        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void precondition(Map &map, const K *v, K *z) const
        {
            lattice.apply(map, v, z);
        }
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void apply(Map &map, const K *z, K *w) const
        {
            collocation.apply(map, z, w);
        }
    };

    // IterateStates integrates initial nodal rates into consistent collocation states in (3), which accepted steps
    // preserve incrementally.
    template <int N, int M, class K>
    struct IterateStates
    {
        SqpState<N, M, K> state;

        SRE_HD IterateStates from(long b) const { return {state.from(b)}; }
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void operator()(Map &map) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            map.transform(Product::Analysis, a.rates.data, a.modes.data, N);
            map.threads(long(N) * a.stages, IntegrateStates<N, M, K>{state, a.modes.data, a.state_modes.data});
            map.transform(Product::Synthesis, a.state_modes.data, a.states.data, N);
        }
    };

    template <int N, int M, class K>
    struct IterateCostates
    {
        SqpState<N, M, K> state;

        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void operator()(Map &map) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            map.transform(Product::Analysis, a.costate_rates.data, a.modes.data, N);
            map.threads(long(N) * a.stages, IntegrateCostates<N, M, K>{state, a.modes.data, a.state_modes.data});
            map.transform(Product::Synthesis, a.state_modes.data, a.costates.data, N);
        }
    };

    // NewtonStep runs one outer iteration of Algorithm 3 and reduces to Zero-Krylov SQP in Corollary 1 at zero Krylov
    // steps.
    template <IsOptimalControlProblem P, int Rho, int Depth, class LatticeReal, class K>
    struct NewtonStep
    {
        static constexpr int N = P::State, M = P::Control, Pair = 2 * N;
        static constexpr int W = TeamWidthFor<N, double>;
        static constexpr int Terms = SqpArrays<N, M, K>::NodeTerms;
        // Block-fused solves use 16 warps for scalar node teams or 8 warps to leave registers for warp-wide view
        // condensation. Block-wide view condensation sets TeamLanes to zero and runs through grid-level phase launches.
        static constexpr int TeamLanes = Team<LatticePhases<N, Rho, Depth, LatticeReal, K>::CondenseWidth>::Block ? 0
                                         : W == 1 ? kBlockTeamLanes
                                                  : kBlockTeamLanes / 2;

        typename P::Data data;
        SqpState<N, M, K> state;
        LatticePhases<N, Rho, Depth, LatticeReal, K> lattice;
        CollocationOperator<N, K> collocation;
        Fgmres<K> fgmres;

        SRE_HD NewtonStep from(long b) const
        {
            return {data, state.from(b), lattice.from(b), collocation.from(b), fgmres.from(b)};
        }

        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void iteration(Map &map) const
        {
            const auto active = map.condition(state.control.results.statuses, kSqpActive);
            evaluate(map);
            map.control(SqpMetrics<N, M, K>{state}, active);
            map.branch(active, [&] { advance(map); });
        }

        // Algorithm 3 (lines 1-2) linearizes dynamics and costs at the current polynomial and accumulates KKT norms.
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void evaluate(Map &map) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const auto beside = map.fork([&] { terminalAndMerit(map); });
            map.template spreadItems<W>(a.stages, LinearizeNodes<P, K>{data, state});
            sumNodeTerms<Terms>(map, a.stages, NodeTerms<Terms>{a.stages, a.node_terms}, a.partials,
                                a.stationarity_sums.data);
            map.transform(Product::Analysis, a.defects.data, a.modes.data, N);
            sumNodeTerms<1>(map, a.stages, DefectModes<N>{a.stages, a.horizons, a.modes.data}, a.partials,
                            a.defect_sums);
            map.join(beside);
        }

        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void terminalAndMerit(Map &map) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            map.template items<W>(1, TerminalModels<P, K>{data, state});
            sumNodeTerms<2>(map, a.stages, MeritNodes<P, K>{data, state}, a.side_partials, a.merit_sums);
        }

        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void advance(Map &map) const
        {
            map.control(RestorationTerminal<N, M, K>{state});
            const auto shifting = map.condition(state.control.shifting);
            map.control(ShiftStart<N, M, K>{state}, shifting);
            map.loop(shifting, [&] { factorAtShift(map, shifting); });
            solve(map);
            recover(map);
            searchAndAccept(map);
        }
        // Algorithm 3 (line 3) eliminates controls, factors the lattice T, and shifts curvature until Morse index is 0.
        SRE_MAPPED
        template <IsMapping Map, class Condition>
        SRE_HD void factorAtShift(Map &map, const Condition &shifting) const
        {
            map.template spreadItems<TeamWidthFor<N, K>>(state.a.stages, EliminateControls<N, M, K>{state});
            lattice.factor(map);
            map.control(ShiftDecision<N, M, K>{state, lattice.a.morse_indices}, shifting);
        }
        // Algorithm 3 (line 4) forms the collocation right-hand side (51) and solves with right-preconditioned FGMRES.
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void solve(Map &map) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            collocation.rightHandSide(map, a.forcing.data, a.anchors.data, a.rhs.data);
            map.control(SolveTolerance<N, M, K>{state, fgmres.a.tolerances});
            fgmres.solve(map, StepOperators<N, Rho, Depth, LatticeReal, K>{lattice, collocation}, a.rhs.data,
                         a.solution.data);
            map.control(RecordKrylov<N, M, K>{state, fgmres.a.iterations, fgmres.a.converged});
        }
        // Algorithm 3 (line 5) integrates phase-space increments (36) and recovers nodal control steps (37).
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void recover(Map &map) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            collocation.trajectory(map, a.solution.data, a.anchors.data, a.pair_states.data);
            map.transform(Product::Synthesis, a.solution.data, a.pair_rates.data, Pair);
            map.template lightItems<W>(a.stages, ControlStep<N, M, K>{state});
            map.template items<W>(1, TerminalStep<N, M, K>{state});
            sumNodeTerms<2>(map, a.stages, StepNodes<N, M, K>{state}, a.partials, a.step_sums);
        }
        // Algorithm 3 (line 5) runs filter backtracking line search and updates the primal-dual iterate.
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void searchAndAccept(Map &map) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const auto searching = map.condition(state.control.searching);
            map.control(LineSearchStart<N, M, K>{state}, searching);
            map.loop(searching, [&] { trial(map, searching); });
            map.threads(a.stages, Accept<N, M, K>{state});
            map.control(AcceptTerminal<N, M, K>{state});
        }
        SRE_MAPPED
        template <IsMapping Map, class Condition>
        SRE_HD void trial(Map &map, const Condition &searching) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            sumNodeTerms<2>(map, a.stages, TrialMeritNodes<P, K>{data, state}, a.partials, a.trial_sums);
            map.control(LineSearchDecision<P, K>{data, state}, searching);
        }
    };
} // namespace sre
