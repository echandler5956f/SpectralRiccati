#pragma once

#include "controller.hpp"

#include <atomic>
#include <memory>
#include <optional>

namespace flight
{
    // Two atomic policy slots let the planning thread publish a fresh plan lock-free while 10 kHz ticks preceding the
    // new measurement timestamp continue reading the outgoing plan causally.
    class CommandSource
    {
    public:
        CommandSource(const Vehicle &vehicle, double plan_lifetime);

        void replace(std::shared_ptr<const Policy> policy);
        std::optional<Control> at(double time, const Measurement &latest) const;

    private:
        Control lower_limits_;
        Control upper_limits_;
        double plan_lifetime_;
        std::atomic<std::shared_ptr<const Policy>> current_{nullptr};
        std::atomic<std::shared_ptr<const Policy>> previous_{nullptr};
    };
} // namespace flight
