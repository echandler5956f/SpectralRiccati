#include "report.hpp"

#include "flight.hpp"
#include "perturbation.hpp"

#include <algorithm>
#include <cstdio>

namespace sre::quadrotor
{
    namespace
    {
        struct LatencySummary
        {
            double median, p99;
        };

        LatencySummary summarize(std::vector<double> latencies)
        {
            std::sort(latencies.begin(), latencies.end());
            return {latencies[latencies.size() / 2], latencies[std::size_t(0.99 * latencies.size())]};
        }

        void printRowLabel(const ConfigurationScore &score)
        {
            std::printf("%-20s %-15s", score.configuration.c_str(), score.form.c_str());
        }
    } // namespace

    void printScorecard(const std::vector<std::string> &problems, const std::vector<double> &starts,
                        const std::vector<ConfigurationScore> &scores, double wall_seconds)
    {
        std::printf("RTI scorecard: flights of %.1f s from perturbed starts (%.0e m, %.0e rad, %.0e m/s, %.0e rad/s), "
                    "commands at %.0f kHz;\nposition RMSE over [%.1f, %.1f] s of each flight, tick latency over "
                    "every tick.\n",
                    kFlightDuration, kPerturbation.position, kPerturbation.attitude, kPerturbation.velocity,
                    kPerturbation.rate, 1e-3 / kCommandPeriod, kWindowStart, kFlightDuration);
        std::printf(
            "Flights start where each window is centred on the reference's closest approach to a control limit:");
        for (std::size_t p = 0; p < problems.size(); ++p) std::printf(" %s %.3f s", problems[p].c_str(), starts[p]);
        std::printf(".\n\n");
        std::printf("%-20s %-15s %8s %8s %7s |", "(s, rho, s_j)", "form", "median", "p99", "Krylov");
        for (const std::string &name : problems) std::printf(" %20s", name.c_str());
        std::printf(" | %9s\n%-20s %-15s %8s %8s %7s |", "worst", "", "", "[ms]", "[ms]", "/ tick");
        for (std::size_t p = 0; p < problems.size(); ++p) std::printf(" %20s", "[m]");
        std::printf(" | %9s\n", "[m]");
        for (const ConfigurationScore &score : scores)
        {
            std::vector<double> pooled;
            long krylov = 0;
            double worst = 0;
            for (const ProblemScore &problem : score.problems)
            {
                pooled.insert(pooled.end(), problem.latencies.begin(), problem.latencies.end());
                krylov += problem.krylov_steps;
                worst = std::max(worst, problem.rmse);
            }
            const LatencySummary latency = summarize(pooled);
            printRowLabel(score);
            std::printf(" %8.3f %8.3f %7.2f |", latency.median, latency.p99, double(krylov) / pooled.size());
            for (const ProblemScore &problem : score.problems) std::printf(" %20.4g", problem.rmse);
            std::printf(" | %9.4g\n", worst);
        }
        std::printf("\ntick latency per problem, median / p99 [ms]\n%-20s %-15s", "(s, rho, s_j)", "form");
        for (const std::string &name : problems) std::printf(" %20s", name.c_str());
        std::printf("\n");
        for (const ConfigurationScore &score : scores)
        {
            printRowLabel(score);
            for (const ProblemScore &problem : score.problems)
            {
                const LatencySummary latency = summarize(problem.latencies);
                std::printf(" %11.3f / %6.3f", latency.median, latency.p99);
            }
            std::printf("\n");
        }
        std::printf("\nwall time %.1f s\n", wall_seconds);
    }
} // namespace sre::quadrotor
