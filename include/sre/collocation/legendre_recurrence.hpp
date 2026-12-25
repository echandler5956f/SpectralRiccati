#pragma once

#include "sre/runtime/host_device.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace sre
{
    inline constexpr int RecurrenceStride = 3;

    // Precomputed shifted Legendre recurrence ratios keep FP64 divisions and square roots off the device.
    inline std::vector<double> legendreRecurrence(int count)
    {
        std::vector<double> table(std::size_t(RecurrenceStride) * count, 0.0);
        for (int k = 0; k < count; ++k)
        {
            if (k > 0)
            {
                table[RecurrenceStride * k] = (2.0 * k - 1.0) / k;
                table[RecurrenceStride * k + 1] = (k - 1.0) / k;
            }
            table[RecurrenceStride * k + 2] = std::sqrt(2.0 * k + 1.0);
        }
        return table;
    }

    template <class Visit>
    SRE_HD void tabulatedLegendreSeries(int count, double c, const double *table, Visit &&visit)
    {
        const double t = 2.0 * c - 1.0;
        double previous = 1.0, current = t;
        for (int k = 0; k < count; ++k)
        {
            double value;
            if (k == 0) value = 1.0;
            else if (k == 1) value = t;
            else
            {
                value = table[RecurrenceStride * k] * t * current - table[RecurrenceStride * k + 1] * previous;
                previous = current;
                current = value;
            }
            visit(k, table[RecurrenceStride * k + 2] * value);
        }
    }
} // namespace sre
