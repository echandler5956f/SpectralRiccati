#include "command_source.hpp"

#include <utility>

namespace flight
{
    CommandSource::CommandSource(const Vehicle &vehicle, double plan_lifetime)
        : lower_limits_(vehicle.lower_limits), upper_limits_(vehicle.upper_limits), plan_lifetime_(plan_lifetime)
    {
    }

    void CommandSource::replace(std::shared_ptr<const Policy> policy)
    {
        previous_.store(current_.load(std::memory_order_acquire), std::memory_order_release);
        current_.store(std::move(policy), std::memory_order_release);
    }

    std::optional<Control> CommandSource::at(double time, const Measurement &latest) const
    {
        auto policy = current_.load(std::memory_order_acquire);
        if (policy && time < policy->get_measured_at()) policy = previous_.load(std::memory_order_acquire);
        if (!policy || time < policy->get_measured_at() || time - policy->get_measured_at() > plan_lifetime_)
            return std::nullopt;
        return policy->command(time, latest).cwiseMax(lower_limits_).cwiseMin(upper_limits_);
    }
} // namespace flight
