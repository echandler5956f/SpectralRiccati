#pragma once

#include <array>
#include <cstdio>
#include <optional>
#include <string>

namespace sre::quadrotor
{
    struct Configuration
    {
        int stages, rho, depth;

        std::string label() const
        {
            return "(" + std::to_string(stages) + ", " + std::to_string(rho) + ", " + std::to_string(depth) + ")";
        }
    };

    inline std::optional<Configuration> parseConfiguration(const char *text)
    {
        Configuration parsed{};
        char rest;
        if (std::sscanf(text, "%d,%d,%d%c", &parsed.stages, &parsed.rho, &parsed.depth, &rest) != 3)
            return std::nullopt;
        return parsed;
    }

    // This stage sweep fixes rho = 2 and s_j = 16 to match Table II and Fig. 4 of Section VIII-B.
    inline constexpr std::array<Configuration, 8> kPaperConfigurations{
        {{16, 2, 16}, {24, 2, 16}, {32, 2, 16}, {48, 2, 16}, {64, 2, 16}, {96, 2, 16}, {128, 2, 16}, {1024, 2, 16}}};
} // namespace sre::quadrotor
