#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    enum SqpStatus : int
    {
        kSqpActive,
        kSqpConverged,
        kSqpCapped,
        kSqpDiverged,
        SqpStatusCount
    };
    inline constexpr const char *kStatusNames[] = {"active", "converged", "capped", "diverged"};
    static_assert(sizeof(kStatusNames) / sizeof(kStatusNames[0]) == SqpStatusCount);

    enum HistoryField
    {
        kHistoryObjective,
        kHistoryDefect,
        kHistoryStationarity,
        kHistoryMerit,
        kHistoryStatus,
        kHistoryKrylov,
        kHistoryKrylovConverged,
        kHistoryStep,
        kHistoryMorse,
        kHistoryShift,
        kHistoryRestoring,
        HistoryWidth
    };
    inline constexpr const char *kHistoryNames[] = {
        "objective",        "defect", "stationarity", "merit", "status",    "krylov_steps",
        "krylov_converged", "step",   "morse",        "shift", "restoring",
    };
    static_assert(sizeof(kHistoryNames) / sizeof(kHistoryNames[0]) == HistoryWidth);

    SRE_HD int historyRows(int max_iterations) { return max_iterations + 1; }

    // Keeping outcomes and history in device memory lets downstream CUDA Graph nodes select multi-start winners without
    // host synchronization. Problem b's record after k steps occupies HistoryWidth doubles at row b * history_rows + k.
    struct SqpResults
    {
        double *objectives, *merits, *defects, *stationarities, *history;
        int *statuses, *iterations;
    };
} // namespace sre
