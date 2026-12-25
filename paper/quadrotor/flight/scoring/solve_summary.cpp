#include "solve_summary.hpp"

#include <algorithm>
#include <stdexcept>

namespace flight
{
    namespace
    {
        double quantile(const std::vector<double> &sorted, double q)
        {
            const double position = q * static_cast<double>(sorted.size() - 1);
            const auto below = static_cast<std::size_t>(position);
            const std::size_t above = std::min(below + 1, sorted.size() - 1);
            return sorted[below] + (position - static_cast<double>(below)) * (sorted[above] - sorted[below]);
        }
    } // namespace

    SolveSummary solveSummary(const std::vector<PlanRecord> &plans, double scored_from)
    {
        std::vector<double> times, steps;
        for (const PlanRecord &plan : plans)
        {
            if (plan.measured_at <= scored_from) continue;
            times.push_back(plan.solve_ms);
            if (plan.krylov_steps) steps.push_back(*plan.krylov_steps);
        }
        if (times.empty()) throw std::invalid_argument("the flight has no scored plans");
        std::sort(times.begin(), times.end());
        SolveSummary summary{times.size(), quantile(times, 0.5), quantile(times, 0.99), std::nullopt};
        if (!steps.empty())
        {
            std::sort(steps.begin(), steps.end());
            const auto zeros = std::count(steps.begin(), steps.end(), 0.0);
            summary.krylov = {quantile(steps, 0.5), static_cast<double>(zeros) / static_cast<double>(steps.size())};
        }
        return summary;
    }
} // namespace flight
