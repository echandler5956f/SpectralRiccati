#pragma once

#include "../reference/reference.hpp"
#include "../vehicle/vehicle.hpp"

#include <vector>

namespace flight
{
    struct ShootingReference
    {
        std::vector<State> states;
        std::vector<Control> controls;
    };

    inline ShootingReference shootingReference(const Reference &reference, double from, double horizon, int intervals)
    {
        const auto points = reference.window(from, horizon, intervals);
        ShootingReference shooting;
        shooting.states.reserve(points.size());
        shooting.controls.reserve(points.size() - 1);
        for (const ReferencePoint &point : points)
        {
            shooting.states.push_back(point.state());
            if (shooting.controls.size() + 1 < points.size()) shooting.controls.push_back(point.control());
        }
        return shooting;
    }
} // namespace flight
