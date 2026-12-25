#include "shooting_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace flight
{
    ShootingPlan::ShootingPlan(double start, double interval, std::vector<State> states)
        : start_(start), interval_(interval), states_(std::move(states))
    {
    }

    ShootingPlan::Point ShootingPlan::locate(double time) const
    {
        const std::size_t intervals = states_.size() - 1;
        const double coordinate = std::clamp((time - start_) / interval_, 0.0, static_cast<double>(intervals));
        const std::size_t interval = std::min(static_cast<std::size_t>(coordinate), intervals - 1);
        return {interval, coordinate - static_cast<double>(interval)};
    }

    State ShootingPlan::stateAt(double time) const
    {
        const auto [interval, fraction] = locate(time);
        const State &left = states_[interval], &right = states_[interval + 1];
        State state = (1.0 - fraction) * left + fraction * right;
        // Aligning antipodal quaternion signs before linear interpolation selects the shorter geodesic arc on SO(3).
        const Eigen::Vector4d from = left.segment<4>(kAttitude);
        Eigen::Vector4d to = right.segment<4>(kAttitude);
        if (from.dot(to) < 0.0) to = -to;
        const Eigen::Vector4d attitude = (1.0 - fraction) * from + fraction * to;
        state.segment<4>(kAttitude) = attitude.normalized();
        return state;
    }
} // namespace flight
