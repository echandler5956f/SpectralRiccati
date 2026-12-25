#pragma once

namespace birkhoff
{
    // Default GMRES cap and 10^-8 relative tolerance match ROL and FastLinSol in [19].
    struct KrylovSettings
    {
        int max_iterations = 200;
        double relative_tolerance = 1e-8;
    };

    struct KrylovResult
    {
        int iterations;
        bool converged;
    };

    struct KrylovStatistics
    {
        long calls = 0;
        long iterations = 0;
        long unconverged = 0;
        double seconds = 0.0;

        void record(const KrylovResult &result, double solve_seconds)
        {
            ++calls;
            iterations += result.iterations;
            unconverged += result.converged ? 0 : 1;
            seconds += solve_seconds;
        }
    };
} // namespace birkhoff
