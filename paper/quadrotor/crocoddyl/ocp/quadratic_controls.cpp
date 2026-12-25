#include "quadratic_controls.hpp"

#include "../../flight/shooting/shifted_controls.hpp"

#include <array>
#include <cmath>
#include <cstddef>

namespace crocoddyl_mpc
{
    namespace
    {
        constexpr std::array<double, 3> kNodes{0.0, 0.5, 1.0};

        double snapToEnd(double time)
        {
            const double nearest = std::round(time);
            return std::abs(time - nearest) < flight::kWholeShiftTolerance ? nearest : time;
        }
    } // namespace

    flight::Control evaluate(const ControlParameters &parameters, double fraction)
    {
        const flight::Control start = parameters.head<4>();
        const flight::Control middle = parameters.segment<4>(4);
        const flight::Control end = parameters.tail<4>();
        const double square = fraction * fraction;
        const double c2 = 2.0 * square - fraction;
        const double c1 = -2.0 * c2 + 2.0 * fraction;
        const double c0 = c2 - 2.0 * fraction + 1.0;
        return c0 * start + c1 * middle + c2 * end;
    }

    void shiftParameters(const std::vector<ControlParameters> &previous, double shift,
                         std::vector<ControlParameters> &controls)
    {
        const std::size_t intervals = previous.size();
        const double nearest = std::round(shift);
        if (std::abs(shift - nearest) < flight::kWholeShiftTolerance)
        {
            const auto whole = static_cast<std::size_t>(nearest);
            for (std::size_t stage = 0; stage + whole < intervals; ++stage) controls[stage] = previous[stage + whole];
            return;
        }
        const auto end = static_cast<double>(intervals);
        for (std::size_t stage = 0; stage < intervals; ++stage)
        {
            for (std::size_t node = 0; node < kNodes.size(); ++node)
            {
                const double time = snapToEnd(static_cast<double>(stage) + shift + kNodes[node]);
                if (time > end) continue;
                const std::size_t source = time == end ? intervals - 1 : static_cast<std::size_t>(std::floor(time));
                const double fraction = time == end ? 1.0 : time - static_cast<double>(source);
                controls[stage].segment<4>(4 * node) = evaluate(previous[source], fraction);
            }
        }
    }
} // namespace crocoddyl_mpc
