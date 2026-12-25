#pragma once

#include "../control/controller.hpp"
#include "../problem.hpp"

#include <functional>
#include <memory>

namespace flight
{
    using ControllerFactory = std::function<std::unique_ptr<Controller>(
        const Vehicle &vehicle, const TrackingWeights &weights, const Timing &timing, int resolution)>;

    int fly(int argc, char **argv, const ControllerFactory &factory);
} // namespace flight
