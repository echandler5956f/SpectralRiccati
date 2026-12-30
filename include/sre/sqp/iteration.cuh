#pragma once

#include "sre/legendre/legendre_constants.hpp"
#include "sre/sqp/filter.cuh"
#include "sre/sqp/sqp_storage.hpp"

namespace sre
{
    template <int N, int M, class K>
    struct SqpStart
    {
        SqpState<N, M, K> state;

        SRE_HD void operator()(int b) const
        {
            const SqpControl &control = state.control;
            control.penalties[b] = 0;
            control.previous_shifts[b] = 0;
            control.filter_counts[b] = 0;
            control.restoring[b] = 0;
            control.stepped[b] = 0;
            control.results.iterations[b] = 0;
            control.results.statuses[b] = kSqpActive;
        }
    };

    template <int N, int M, class K>
    struct IntegrateStates
    {
        SqpState<N, M, K> state;
        const double *rate_modes;
        double *state_modes;

        SRE_DEVICE void operator()(int b, int e) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const long s = a.stages;
            const int c = e / a.stages, k = e % a.stages;
            const double tau = a.horizons[b], x0 = a.initial_states(b, c);
            const double *v = rate_modes + (long(b) * N + c) * s;
            state_modes[(long(b) * N + c) * s + k] = tau * integratedMode(v, k, s) + (k == 0 ? x0 : 0.0);
            if (k == 0) a.terminal_states(b, c) = x0 + tau * v[0];
        }
    };

    // The boundary identity (9) turns backward integration from nu_f into forward integration from nu_f - tau e_0^T v.
    template <int N, int M, class K>
    struct IntegrateCostates
    {
        SqpState<N, M, K> state;
        const double *rate_modes;
        double *costate_modes;

        SRE_DEVICE void operator()(int b, int e) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const long s = a.stages;
            const int c = e / a.stages, k = e % a.stages;
            const double tau = a.horizons[b];
            const double *v = rate_modes + (long(b) * N + c) * s;
            const double start = k == 0 ? a.terminal_costates(b, c) - tau * v[0] : 0.0;
            costate_modes[(long(b) * N + c) * s + k] = tau * integratedMode(v, k, s) + start;
        }
    };

    // SqpMetrics combines the integrated dynamics defect and quadrature stationarity norm (Algorithm 3, line 1) to
    // update status and history.
    template <int N, int M, class K>
    struct SqpMetrics
    {
        SqpState<N, M, K> state;

        SRE_HD void operator()(int b) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const SqpControl &control = state.control;
            const SqpResults &results = control.results;
            const SqpSettings &settings = state.settings;
            const double half = 0.5 * a.horizons[b];
            const double defect = sqrt(a.defect_sums[b]);
            const double *stationary = a.stationarity_sums.at(b);
            const double stationarity =
                sqrt(half * half * (stationary[0] + stationary[1]) + a.terminal_stationarity[b]);
            const double objective = a.horizons[b] * a.merit_sums[2 * b] + a.terminal_costs[b];
            const double merit_defect = sqrt(a.merit_sums[2 * b + 1]);
            const double merit = objective + control.penalties[b] * merit_defect;
            const int status =
                !(isfinite(objective) && isfinite(defect) && isfinite(stationarity) && isfinite(merit)) ? kSqpDiverged
                : results.iterations[b] >= settings.min_iterations && defect <= settings.defect_tolerance &&
                        stationarity <= settings.stationarity_tolerance
                    ? kSqpConverged
                : results.iterations[b] >= settings.max_iterations ? kSqpCapped
                                                                   : kSqpActive;
            results.objectives[b] = objective;
            results.merits[b] = merit;
            results.defects[b] = defect;
            results.stationarities[b] = stationarity;
            results.statuses[b] = status;
            control.stepped[b] = 0;
            double *row = state.row(b);
            row[kHistoryObjective] = objective;
            row[kHistoryDefect] = defect;
            row[kHistoryStationarity] = stationarity;
            row[kHistoryMerit] = merit;
            row[kHistoryStatus] = status;
            if (control.restoring[b] && merit_defect <= kRestorationReduction * control.restoration_defects[b] &&
                filterAdmits(control, b, merit_defect, objective))
                control.restoring[b] = 0;
            row[kHistoryRestoring] = control.restoring[b];
        }
    };

    template <int N, int M, class K>
    struct RecordKrylov
    {
        SqpState<N, M, K> state;
        const int *iterations, *converged;

        SRE_HD void operator()(int b) const
        {
            double *row = state.row(b);
            row[kHistoryKrylov] = iterations[b];
            row[kHistoryKrylovConverged] = converged[b];
        }
    };

    template <int N, int M, class K>
    struct AcceptTerminal
    {
        SqpState<N, M, K> state;

        SRE_HD void operator()(int b) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const SqpControl &control = state.control;
            const double alpha = control.alphas[b];
            for (int c = 0; c < N; ++c)
            {
                a.terminal_states(b, c) += alpha * a.terminal_steps(b, c);
                if (!control.restoring[b])
                    a.terminal_costates(b, c) += alpha * (a.terminal_targets(b, c) - a.terminal_costates(b, c));
            }
            double *row = state.row(b);
            row[kHistoryStep] = alpha;
            control.stepped[b] = 1;
            control.results.iterations[b] += 1;
            if (!state.settings.evaluate_last_iterate && control.results.iterations[b] == state.settings.max_iterations)
            {
                control.results.statuses[b] = kSqpCapped;
                row[kHistoryStatus] = kSqpCapped;
            }
        }
    };
} // namespace sre
