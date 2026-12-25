#pragma once

#include "../vehicle/vehicle.hpp"

#include <vector>

namespace flight
{
    class ShootingPlan
    {
    public:
        struct Point
        {
            std::size_t interval;
            double fraction;
        };

        ShootingPlan(double start, double interval, std::vector<State> states);

        Point locate(double time) const;
        State stateAt(double time) const;

    private:
        double start_;
        double interval_;
        std::vector<State> states_;
    };
} // namespace flight
