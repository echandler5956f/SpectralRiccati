#pragma once

#include "sre/lattice/morse_index.cuh"
#include "sre/sqp/sqp_storage.hpp"

namespace sre
{
    // Primal-dual inertia regularization shifts Q and R by delta I until the total Haynsworth Morse index reaches zero.
    // Each step starts unshifted unless the decayed prior shift still exceeds the initial shift threshold, where
    // warm-starting from it avoids a wasted factorization. Exhausting max_shift_rounds halts the problem as
    // kSqpDiverged rather than stepping on an indefinite or rank-deficient KKT system. The shift parameters correspond
    // to delta_w^0, kappa_w^-, kappa_bar_w^+, and kappa_w^+ in Algorithm IC of Waechter and Biegler (2006), where
    // delta_w^0 scales with the mean curvature per variable.
    inline constexpr double kShiftStart = 1e-4, kShiftDecay = 1.0 / 3.0;
    inline constexpr double kShiftFirstGrowth = 100.0, kShiftGrowth = 8.0;

    template <int N, int M, class K>
    SRE_HD double firstShift(const SqpArrays<N, M, K> &a, int b)
    {
        constexpr int Terms = SqpArrays<N, M, K>::NodeTerms;
        return kShiftStart * a.stationarity_sums(b, Terms - 1);
    }

    template <int N, int M, class K>
    struct ShiftStart
    {
        SqpState<N, M, K> state;

        SRE_HD void operator()(int b) const
        {
            const SqpControl &control = state.control;
            const double decayed = kShiftDecay * control.previous_shifts[b];
            control.shifting[b] = 1;
            control.shifts[b] = decayed >= firstShift(state.a, b) ? decayed : 0.0;
            control.shift_rounds[b] = 0;
            control.control_counts[b] = 0;
        }
    };

    template <int N, int M, class K>
    struct ShiftDecision
    {
        SqpState<N, M, K> state;
        const long long *morse_indices;

        SRE_HD void operator()(int b) const
        {
            const SqpControl &control = state.control;
            const long long count = morse_indices[b] + control.control_counts[b];
            control.control_counts[b] = 0;
            double *row = state.row(b);
            const bool finite = !nonFiniteMorse(morse_indices[b]);
            if (finite && control.shift_rounds[b] == 0) row[kHistoryMorse] = count;
            control.shift_rounds[b] += 1;
            if (!finite || (count != 0 && control.shift_rounds[b] >= state.settings.max_shift_rounds))
            {
                control.shifting[b] = 0;
                control.results.statuses[b] = kSqpDiverged;
                row[kHistoryStatus] = kSqpDiverged;
                return;
            }
            const double delta = control.shifts[b], previous = control.previous_shifts[b];
            if (count == 0)
            {
                control.shifting[b] = 0;
                control.previous_shifts[b] = delta;
                row[kHistoryShift] = delta;
            }
            else
                control.shifts[b] = delta > 0.0      ? delta * (previous > 0.0 ? kShiftGrowth : kShiftFirstGrowth)
                                    : previous > 0.0 ? kShiftDecay * previous
                                                     : firstShift(state.a, b);
        }
    };
} // namespace sre
