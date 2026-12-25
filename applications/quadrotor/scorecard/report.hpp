#pragma once

#include <string>
#include <vector>

namespace sre::quadrotor
{
    struct ProblemScore
    {
        std::vector<double> latencies;
        long krylov_steps;
        double rmse;
    };

    struct ConfigurationScore
    {
        std::string configuration, form;
        std::vector<ProblemScore> problems;
    };

    void printScorecard(const std::vector<std::string> &problems, const std::vector<double> &starts,
                        const std::vector<ConfigurationScore> &scores, double wall_seconds);
} // namespace sre::quadrotor
