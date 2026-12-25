#pragma once

#include "sre/collocation/node_geometry.hpp"
#include "sre/legendre/dense_product_tables.hpp"
#include "sre/recording/solver_fields.hpp"
#include "sre/sqp/sqp_settings.hpp"

#include <cstddef>

namespace sre::cpu
{
    struct CpuSolverInputs
    {
        NodeGeometry geometry;
        DenseProductTables tables;
        int batch, threads;
        SqpSettings settings;
    };

    // Runtime-compiled CPU solver shared objects export only this C function-pointer table over POD structs so the
    // host binary and the user's system C++ compiler need not share a C++ standard-library ABI.
    struct CpuSolverInterface
    {
        void *(*create)(const CpuSolverInputs &inputs, char *message, std::size_t message_bytes);
        void (*destroy)(void *solver);
        void (*run)(void *solver);
        const SolverFields *(*fields)(const void *solver);
    };

    inline constexpr const char *kCpuSolverSymbol = "sreCpuSolver";
} // namespace sre::cpu
