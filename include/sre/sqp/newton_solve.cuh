#pragma once

#include "sre/gains/chart_phases.cuh"
#include "sre/mapping/mapping.hpp"
#include "sre/problem/stage_model.hpp"
#include "sre/sqp/newton_arrays.cuh"
#include "sre/sqp/newton_step.cuh"

namespace sre
{
    // NewtonSolve runs the outer loop of Algorithm 3. It integrates initial rates into consistent states (and costates
    // when requested), steps active problems through NewtonStep, and updates the rational gain chart (49) after each
    // accepted step.
    template <IsOptimalControlProblem P, int Rho, int Depth, class LatticeReal, class K>
    struct NewtonSolve
    {
        static constexpr int N = P::State, M = P::Control;
        using Iteration = NewtonStep<P, Rho, Depth, LatticeReal, K>;
        static constexpr int TeamLanes = Iteration::TeamLanes;

        Iteration step;
        ChartPhases<N, M, FieldReal<LatticeReal>> chart;

        SRE_HD NewtonSolve from(long b) const { return {step.from(b), chart.from(b)}; }
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void operator()(Map &map) const
        {
            const SqpState<N, M, K> &state = step.state;
            const auto active = map.condition(state.control.results.statuses, kSqpActive);
            map.control(SqpStart<N, M, K>{state}, active);
            IterateStates<N, M, K>{state}(map);
            if (state.settings.integrate_costates) IterateCostates<N, M, K>{state}(map);
            map.loop(active, [&] { iteration(map, active); });
        }

    private:
        SRE_MAPPED
        template <IsMapping Map, class Condition>
        SRE_HD void iteration(Map &map, const Condition &active) const
        {
            step.iteration(map);
            map.vote(active);
            if (step.state.settings.gains) updateChart(map);
        }

        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void updateChart(Map &map) const
        {
            const auto stepped = map.condition(step.state.control.stepped);
            map.vote(stepped);
            map.branch(stepped, [&] { chart(map); });
        }
    };

    template <IsOptimalControlProblem P, int Depth, int Rho, class LatticeReal, class K>
    SRE_HD NewtonSolve<P, Rho, Depth, LatticeReal, K>
    newtonSolve(const typename P::Data &data, const SqpState<P::State, P::Control, K> &state,
                const LatticeTables<LatticeReal> &tables,
                const NewtonArrays<P::State, P::Control, Rho, LatticeReal, K> &arrays, const Fgmres<K> &krylov)
    {
        const SqpArrays<P::State, P::Control, K> &a = state.a;
        return {{data,
                 state,
                 {tables, arrays.lattice, arrays.lattice_scratch, a.hamiltonians.data, a.horizons,
                  a.terminal_hessians.data, state.settings.gains},
                 {a.stages, a.hamiltonians.data, a.horizons, a.terminal_hessians.data, arrays.collocation},
                 krylov},
                {arrays.lattice.value_hessians.data, arrays.lattice.filter_covariances.data, a.control_jacobians.data,
                 a.cross_hessians.data, a.inverse_control_hessians.data, arrays.chart}};
    }
} // namespace sre
