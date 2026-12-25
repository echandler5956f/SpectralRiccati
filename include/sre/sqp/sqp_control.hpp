#pragma once

#include "sre/runtime/batch_arrays.hpp"
#include "sre/sqp/sqp_results.hpp"

namespace sre
{
    struct SqpControl
    {
        int history_rows;
        SqpResults results;
        double *alphas, *penalties, *objective_slopes, *reference_defects, *initial_defects, *filters;
        double *shifts, *previous_shifts;
        int *searching, *backtracks, *filter_counts, *shifting, *shift_rounds, *control_counts;
        int *restoring;
        double *restoration_defects;
        int *stepped;

        template <class Visit>
        SRE_HD void forEachArray(Visit &&visit)
        {
            visit(results.objectives, 1L);
            visit(results.merits, 1L);
            visit(results.defects, 1L);
            visit(results.stationarities, 1L);
            visit(results.history, long(history_rows) * HistoryWidth);
            visit(results.statuses, 1L);
            visit(results.iterations, 1L);
            visit(alphas, 1L);
            visit(penalties, 1L);
            visit(objective_slopes, 1L);
            visit(reference_defects, 1L);
            visit(initial_defects, 1L);
            visit(filters, 2L * history_rows);
            visit(shifts, 1L);
            visit(previous_shifts, 1L);
            visit(searching, 1L);
            visit(backtracks, 1L);
            visit(filter_counts, 1L);
            visit(shifting, 1L);
            visit(shift_rounds, 1L);
            visit(control_counts, 1L);
            visit(restoring, 1L);
            visit(restoration_defects, 1L);
            visit(stepped, 1L);
        }
    };
} // namespace sre
