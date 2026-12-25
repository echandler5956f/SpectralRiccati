#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace flight
{
    // Snapping fractional shifts within 1e-10 of an integer keeps floating-point division of elapsed time by the
    // shooting step from triggering spurious sub-interval interpolation.
    inline constexpr double kWholeShiftTolerance = 1e-10;

    struct IntervalShift
    {
        std::size_t whole;
        double fraction;
    };

    inline IntervalShift intervalShift(double shift)
    {
        auto whole = static_cast<std::size_t>(std::floor(shift));
        double fraction = shift - static_cast<double>(whole);
        if (fraction < kWholeShiftTolerance)
        {
            fraction = 0.0;
        }
        else if (1.0 - fraction < kWholeShiftTolerance)
        {
            ++whole;
            fraction = 0.0;
        }
        return {whole, fraction};
    }

    template <typename Control>
    void shiftControl(const std::vector<Control> &previous, std::size_t stage, IntervalShift shift, Control &control)
    {
        const std::size_t source = stage + shift.whole;
        if (source >= previous.size()) return;
        if (shift.fraction == 0.0)
        {
            control = previous[source];
            return;
        }
        const Control &right = source + 1 < previous.size() ? previous[source + 1] : control;
        control = (1.0 - shift.fraction) * previous[source] + shift.fraction * right;
    }
} // namespace flight
