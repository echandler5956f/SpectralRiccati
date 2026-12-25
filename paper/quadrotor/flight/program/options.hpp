#pragma once

#include "../problem.hpp"

#include <filesystem>
#include <optional>

namespace flight
{
    enum class Clock
    {
        Lockstep,
        Realtime,
    };

    struct Options
    {
        int resolution = 0;
        Clock clock = Clock::Lockstep;
        Timing timing;
        int warm_up_cycles = 1;
        int scored_cycles = 3;
        double solve_time = 0.0;
        std::optional<int> vehicle_cpu;
        std::optional<int> controller_cpu;
        std::optional<std::filesystem::path> trace;
    };

    Options parseOptions(int argc, char **argv);
} // namespace flight
