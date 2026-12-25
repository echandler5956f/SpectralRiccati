#pragma once

namespace sre
{
    // Per-problem iteration caps bound every device loop so slow or infeasible members never stall an active batch.
    struct SqpSettings
    {
        int max_iterations = 60;
        // Skipping the final evaluation after a capped step avoids extra model calls in single-step real-time loops.
        bool evaluate_last_iterate = true;
        // Holding off convergence tests until min_iterations lets continuation schedules finish annealing first.
        int min_iterations = 0;
        double defect_tolerance = 1e-6;
        double stationarity_tolerance = 1e-6;
        double krylov_tolerance = 1e-10;
        double oversolve_margin = 0.0;
        // Setting krylov_max_iterations to zero yields the single-sweep Zero-Krylov SQP method of Corollary 1.
        int krylov_max_iterations = 50;
        int krylov_cycle_length = 50;
        bool line_search = true;
        double armijo = 1e-4;
        double backtrack = 0.5;
        int max_backtracks = 8;
        double penalty_margin = 1.1;
        int max_shift_rounds = 12;
        bool gains = false;
        // Rebuilding nodal costates from costate_rates before step 0 restores integral consistency (40) after
        // polynomial warm-start resampling.
        bool integrate_costates = false;

        template <class Visit>
        static void forEachSetting(Visit &&visit)
        {
            visit("max_iterations", &SqpSettings::max_iterations);
            visit("evaluate_last_iterate", &SqpSettings::evaluate_last_iterate);
            visit("min_iterations", &SqpSettings::min_iterations);
            visit("defect_tolerance", &SqpSettings::defect_tolerance);
            visit("stationarity_tolerance", &SqpSettings::stationarity_tolerance);
            visit("krylov_tolerance", &SqpSettings::krylov_tolerance);
            visit("oversolve_margin", &SqpSettings::oversolve_margin);
            visit("krylov_max_iterations", &SqpSettings::krylov_max_iterations);
            visit("krylov_cycle_length", &SqpSettings::krylov_cycle_length);
            visit("line_search", &SqpSettings::line_search);
            visit("armijo", &SqpSettings::armijo);
            visit("backtrack", &SqpSettings::backtrack);
            visit("max_backtracks", &SqpSettings::max_backtracks);
            visit("penalty_margin", &SqpSettings::penalty_margin);
            visit("max_shift_rounds", &SqpSettings::max_shift_rounds);
            visit("gains", &SqpSettings::gains);
            visit("integrate_costates", &SqpSettings::integrate_costates);
        }
    };
} // namespace sre
