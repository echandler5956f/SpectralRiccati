#pragma once

#include "sre/krylov/givens.cuh"
#include "sre/runtime/field_runs.cuh"

#include <stdexcept>

namespace sre
{
    template <class K>
    void requireFgmresShape(long length, int cycle_length)
    {
        if (cycle_length < 1 || cycle_length > MaxCycleLength)
            throw std::invalid_argument("FGMRES cycle length must lie in [1, MaxCycleLength]");
        if (length % FieldRun<K> != 0)
            throw std::invalid_argument("FGMRES fields hold a whole number of their scalar's widest runs");
    }

    template <class K>
    void requireFgmresTolerance(double tolerance)
    {
        if (tolerance < kTightestTolerance<K>)
            throw std::invalid_argument("the FGMRES tolerance is tighter than its fields' scalar holds");
    }
} // namespace sre
