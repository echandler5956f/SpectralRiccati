#pragma once

#include "sre/linalg/field.hpp"
#include "sre/linalg/packed_hamiltonian.hpp"
#include "sre/runtime/batch_arrays.hpp"
#include "sre/scan/ordered_sums.cuh"
#include "sre/sqp/sqp_control.hpp"
#include "sre/sqp/sqp_settings.hpp"

namespace sre
{
    template <int N, int M, class K>
    struct SqpArrays
    {
        static constexpr int Pair = 2 * N;
        static constexpr int NodeTerms = 3;
        int stages;

        // We store nodal rates and controls as the primary iterate and integrate them into states and costates.
        ProblemField<double, N> initial_states;
        ItemField<double, N> rates;
        ItemField<double, M> controls;
        ItemField<double, N> states;
        ProblemField<double, N> terminal_states;
        ItemField<double, N> costates, costate_rates;
        ProblemField<double, N> terminal_costates;

        // LinearizeNodes and EliminateControls fill these LQ blocks from (2) and reduced Hamiltonians from (17).
        ItemField<K, PackedHamiltonianSize<N>> hamiltonians;
        ItemField<double, Pair> forcing;
        ItemField<double, N> defects;
        ItemField<double, N * M> control_jacobians;
        ItemField<double, M * M> inverse_control_hessians;
        ItemField<double, N * M> cross_hessians;
        ItemField<double, M> control_gradients;
        ItemField<double, N> state_gradients;
        ItemField<double, N * N> state_jacobians, state_hessians;
        ItemField<double, M * M> control_hessians;
        ItemField<double, M> control_residuals;
        ItemField<double, N> costate_residuals;
        double *horizons;
        ProblemField<double, TriangleSize<N>> terminal_hessians;
        ProblemField<double, N> terminal_gradients;
        ProblemField<double, Pair> anchors;

        // Collocation, FGMRES, and step recovery write the right-hand side (51), modal step, and control steps here.
        ItemField<K, Pair> rhs, solution, pair_states, pair_rates;
        ItemField<double, M> control_steps;
        ProblemField<double, N> terminal_steps, terminal_targets;

        // Transform scratch and warp-tree reduction buffers accumulate KKT defect and stationarity norms and merit.
        ItemField<double, N> modes, state_modes;
        ItemField<double, NodeTerms> node_terms;
        double *partials, *side_partials;
        ProblemField<double, NodeTerms> stationarity_sums;
        double *terminal_stationarity, *terminal_costs, *defect_sums, *merit_sums, *step_sums, *trial_sums;

        template <class Visit>
        SRE_HD void forEachArray(Visit &&visit)
        {
            visitFields(visit, stages, states, rates, costates, costate_rates, controls, defects, state_gradients,
                        costate_residuals, control_gradients, control_residuals, state_jacobians, state_hessians,
                        control_jacobians, cross_hessians, control_hessians, inverse_control_hessians, hamiltonians,
                        forcing, rhs, solution, pair_states, pair_rates, control_steps, modes, state_modes, node_terms);
            visitFields(visit, 1, initial_states, terminal_states, terminal_costates, terminal_gradients,
                        terminal_hessians, anchors, terminal_steps, terminal_targets, stationarity_sums);
            visit(partials, NodeTerms * sumCapacity(stages));
            visit(side_partials, NodeTerms * sumCapacity(stages));
            visit(horizons, 1L);
            visit(terminal_stationarity, 1L);
            visit(terminal_costs, 1L);
            visit(defect_sums, 1L);
            visit(merit_sums, 2L);
            visit(step_sums, 2L);
            visit(trial_sums, 2L);
        }
    };

    template <int N, int M, class K>
    struct SqpState
    {
        SqpArrays<N, M, K> a;
        SqpControl control;
        SqpSettings settings;
        const double *weights;
        int first;

        SRE_HD SqpState from(long b) const
        {
            return {fromProblem(a, b), fromProblem(control, b), settings, weights, first + int(b)};
        }
        SRE_HD double *row(int b) const
        {
            return control.results.history +
                   (long(b) * control.history_rows + control.results.iterations[b]) * HistoryWidth;
        }
    };
} // namespace sre
