#pragma once

#include "sre/collocation/node_geometry.hpp"
#include "sre/gains/chart_phases.cuh"
#include "sre/problem/pointwise_problem.cuh"
#include "sre/recording/solver_fields.hpp"
#include "sre/runtime/host_device.hpp"
#include "sre/sqp/sqp_control.hpp"
#include "sre/sqp/sqp_results.hpp"
#include "sre/sqp/sqp_storage.hpp"

namespace sre
{
    // Registering the solver's arrays in listFields exposes their names, types, and shapes uniformly to host replay and
    // Python bindings.
    template <class P, class K>
    SRE_HD void listFields(SolverFields &f, long batch, const NodeGeometry &geometry,
                           const ProblemParameters &parameters, const SqpControl &control,
                           const SqpArrays<P::State, P::Control, K> &a, const ChartArrays<P::State, P::Control> &chart)
    {
        constexpr int N = P::State, M = P::Control, Q = P::Parameters;
        const SqpResults &results = control.results;
        const long B = batch, s = a.stages;
        f.count = 0;
        f.add("nodes", const_cast<double *>(geometry.nodes), s);
        f.add("weights", const_cast<double *>(geometry.weights), s);

        f.add("horizons", a.horizons, B);
        f.add("initial_states", a.initial_states.data, B, N);
        f.add("stage_parameters", parameters.stage, B, Q, s);
        f.add("terminal_parameters", parameters.terminal, B, Q);
        f.add("rates", a.rates.data, B, N, s);
        f.add("controls", a.controls.data, B, M, s);
        f.add("costates", a.costates.data, B, N, s);
        f.add("costate_rates", a.costate_rates.data, B, N, s);
        f.add("terminal_costates", a.terminal_costates.data, B, N);

        f.add("states", a.states.data, B, N, s);
        f.add("terminal_states", a.terminal_states.data, B, N);
        f.add("chart", chart.nodal, B, ChartArrays<N, M>::Fields, chart.stages);
        f.add("objectives", results.objectives, B);
        f.add("merits", results.merits, B);
        f.add("defects", results.defects, B);
        f.add("stationarities", results.stationarities, B);
        f.add("statuses", results.statuses, B);
        f.add("iterations", results.iterations, B);
        f.add("history", results.history, B, control.history_rows, HistoryWidth);

        f.add("state_jacobians", a.state_jacobians.data, B, N * N, s);
        f.add("control_jacobians", a.control_jacobians.data, B, N * M, s);
        f.add("state_hessians", a.state_hessians.data, B, N * N, s);
        f.add("control_hessians", a.control_hessians.data, B, M * M, s);
        f.add("cross_hessians", a.cross_hessians.data, B, N * M, s);
    }
} // namespace sre
