#pragma once

#include "configurations.hpp"
#include "flight.hpp"
#include "flight_start.hpp"
#include "perturbation.hpp"
#include "report.hpp"

#include "../controller/rti_control.hpp"
#include "../reference/catalog.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace sre::quadrotor
{
    using Problems = decltype(scorecardProblems());

    inline const char *name(ChainForm form) { return form == ChainForm::Resolvent ? "resolvent" : "Riccati-Kalman"; }

    template <class Window, class MakeController>
    ConfigurationScore scoreConfiguration(const MakeController &make, const Configuration &configuration,
                                          ChainForm form, const Problems &problems, const std::vector<double> &starts)
    {
        const Constants constants = paperConstants();
        Window window;
        const std::unique_ptr<RtiControl> controller =
            make(configuration, form, constants, flightSettings(configuration.stages), window);
        // One untimed warm-up tick captures the CUDA graph on the GPU or wakes worker threads on the CPU before
        // latency timing begins.
        window.set(problems[0].reference);
        controller->start();
        controller->tick(starts[0],
                         perturbedStart(constants, problems[0].reference, starts[0], 0, int(problems.size())));
        ConfigurationScore score{configuration.label(), name(form), {}};
        for (int p = 0; p < int(problems.size()); ++p)
        {
            const FlightRecord flight =
                fly(*controller, window, constants, problems[p].reference, starts[p],
                    perturbedStart(constants, problems[p].reference, starts[p], p, int(problems.size())));
            score.problems.push_back(
                {flight.latencies, flight.krylov_steps, std::sqrt(flight.squared_error / flight.samples)});
        }
        return score;
    }

    template <class Window, class MakeController>
    int runScorecard(int argc, char **argv, const MakeController &make)
    {
        const auto start = std::chrono::steady_clock::now();
        std::vector<Configuration> configurations(kPaperConfigurations.begin(), kPaperConfigurations.end());
        if (argc > 0) configurations.clear();
        for (int i = 0; i < argc; ++i)
        {
            const std::optional<Configuration> configuration = parseConfiguration(argv[i]);
            if (!configuration)
            {
                std::fprintf(stderr, "%s is not a configuration s,rho,s_j\n", argv[i]);
                return 1;
            }
            configurations.push_back(*configuration);
        }
        const Problems problems = scorecardProblems();
        std::vector<std::string> names;
        std::vector<double> starts;
        for (const CatalogProblem &problem : problems)
        {
            names.push_back(problem.name);
            starts.push_back(flightStart(paperConstants(), problem.reference));
        }
        std::vector<ConfigurationScore> scores;
        for (const Configuration &configuration : configurations)
            for (const ChainForm form : {ChainForm::Resolvent, ChainForm::RiccatiKalman})
                scores.push_back(scoreConfiguration<Window>(make, configuration, form, problems, starts));
        printScorecard(names, starts, scores,
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        return 0;
    }
} // namespace sre::quadrotor
