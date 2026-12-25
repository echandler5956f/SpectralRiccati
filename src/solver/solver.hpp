#pragma once

#include "sre/recording/solver_fields.hpp"
#include "sre/sqp/sqp_settings.hpp"

#include <string>

namespace sre
{
    struct ProblemSizes
    {
        int states, controls, parameters, stages, batch;
    };

    // SolverOptions selects at runtime the lattice parameters and precision options that NewtonSqp fixes as template
    // arguments.
    struct SolverOptions
    {
        int view_modes = 2, view_depth = 16;
        std::string chain_step = "ResolventStep", lattice_real = "double", krylov_real = "double";
        // Block-fused batch kernels run fastest once compiled, while disabling fusion skips their ~30 s NVRTC build.
        bool fused_batches = true;
    };

    // Solver executes Algorithm 3 for state and control dimensions chosen at runtime, keeping its buffers resident in
    // either device or host memory.
    class Solver
    {
    public:
        virtual ~Solver() = default;

        virtual void run() = 0;
        virtual const SolverFields &get_fields() const = 0;
        virtual bool onGpu() const = 0;
        virtual void read(const SolverField &field, void *host) const = 0;
        virtual void write(const SolverField &field, const void *values) = 0;
    };
} // namespace sre
