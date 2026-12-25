#pragma once

#include "problem_kernels.hpp"
#include "solver.hpp"

#include "sre/sqp/sqp_settings.hpp"

#include <memory>

namespace sre
{
    // RuntimeSolver is constructed behind makeSolver so host-only nanobind translation units never see CUDA
    // kernel-launch syntax.
    std::unique_ptr<Solver> makeSolver(ProblemKernels &kernels, const ProblemSizes &sizes, const SolverOptions &options,
                                       const SqpSettings &settings);
} // namespace sre
