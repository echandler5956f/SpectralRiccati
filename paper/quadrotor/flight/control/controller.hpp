#pragma once

#include "../reference/reference.hpp"
#include "../vehicle/vehicle.hpp"

#include <memory>
#include <optional>

namespace flight
{
    struct Measurement
    {
        double time = 0.0;
        State state = State::Zero();
    };

    class Policy
    {
    public:
        explicit Policy(double measured_at) : measured_at_(measured_at) {}
        virtual ~Policy() = default;

        virtual Control command(double time, const Measurement &latest) const = 0;
        double get_measured_at() const { return measured_at_; }

    private:
        double measured_at_;
    };

    class Controller
    {
    public:
        virtual ~Controller() = default;

        virtual std::shared_ptr<const Policy> plan(const Measurement &measurement, const Reference &reference) = 0;
        virtual std::optional<int> get_krylov_steps() const { return std::nullopt; }
    };
} // namespace flight
