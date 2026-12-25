#pragma once

#include "sre/linalg/matrix.hpp"
#include "sre/problem/stage_model.hpp"
#include "sre/sqp/filter.cuh"
#include "sre/sqp/sqp_storage.hpp"

namespace sre
{
    // LineSearchStart updates a monotonic dual-norm penalty floor to report the diagnostic exact l2 merit alongside
    // filter globalization.
    template <int N, int M, class K>
    struct LineSearchStart
    {
        SqpState<N, M, K> state;

        SRE_HD void operator()(int b) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const SqpControl &control = state.control;
            const SqpResults &results = control.results;
            control.alphas[b] = 1.0;
            control.backtracks[b] = 0;
            control.searching[b] = state.settings.line_search;
            if (!control.searching[b]) return;
            double slope = a.step_sums[2 * b];
            for (int c = 0; c < N; ++c) slope += a.terminal_gradients(b, c) * a.terminal_steps(b, c);
            const double defect = sqrt(a.merit_sums[2 * b + 1]);
            const double floor = state.settings.penalty_margin * a.horizons[b] * sqrt(a.step_sums[2 * b + 1]);
            control.penalties[b] = fmax(control.penalties[b], floor);
            results.merits[b] = results.objectives[b] + control.penalties[b] * defect;
            state.row(b)[kHistoryMerit] = results.merits[b];
            control.objective_slopes[b] = slope;
            control.reference_defects[b] = defect;
            if (results.iterations[b] == 0) control.initial_defects[b] = defect;
        }
    };

    template <IsOptimalControlProblem P, class K>
    struct LineSearchDecision
    {
        static constexpr int N = P::State, M = P::Control;
        typename P::Data data;
        SqpState<N, M, K> state;

        SRE_HD void operator()(int b) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const SqpControl &control = state.control;
            const SqpSettings &settings = state.settings;
            const double alpha = control.alphas[b];
            Vector<double, N> x;
            for (int c = 0; c < N; ++c) x(c, 0) = a.terminal_states(b, c) + alpha * a.terminal_steps(b, c);
            const double objective =
                a.horizons[b] * a.trial_sums[2 * b] + P::template terminalCost<double>(data, state.first + b, x);
            const double defect = sqrt(a.trial_sums[2 * b + 1]);
            const double objective0 = control.results.objectives[b], defect0 = control.reference_defects[b];
            const double slope = control.objective_slopes[b], scale = fmax(1.0, control.initial_defects[b]);
            const bool exhausted = control.backtracks[b] >= settings.max_backtracks;
            bool accepted;
            if (control.restoring[b]) accepted = isfinite(defect) && defect <= (1 - settings.armijo * alpha) * defect0;
            else
            {
                const bool admissible = isfinite(objective) && isfinite(defect) && defect <= kDefectCeiling * scale &&
                                        filterAdmits(control, b, defect, objective);
                const bool on_objective =
                    slope < 0 && defect0 <= kDefectFloor * scale &&
                    alpha * pow(-slope, kObjectivePower) > kSwitchingScale * pow(defect0, kDefectPower);
                accepted = admissible && (on_objective ? objective <= objective0 + settings.armijo * alpha * slope
                                                       : defect <= (1 - kFilterMargin) * defect0 ||
                                                             objective <= objective0 - kFilterMargin * defect0);
                if (accepted && !on_objective)
                    filterAdd(control, b, (1 - kFilterMargin) * defect0, objective0 - kFilterMargin * defect0);
                if (!accepted && exhausted)
                {
                    filterAdd(control, b, (1 - kFilterMargin) * defect0, objective0 - kFilterMargin * defect0);
                    control.restoring[b] = 1;
                    control.restoration_defects[b] = defect0;
                    control.alphas[b] = 0.0;
                }
            }
            if (accepted || exhausted) control.searching[b] = 0;
            else
            {
                control.alphas[b] = alpha * settings.backtrack;
                control.backtracks[b] += 1;
            }
        }
    };
} // namespace sre
