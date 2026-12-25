#include "cpu/cpu_solver.hpp"

#include "sre/chain/chain_steps.cuh"
#include "sre/cpu/sqp/cpu_newton_sqp.hpp"
#include "sre/legendre/host_legendre.hpp"
#include "sre/problem/pointwise_problem.cuh"

#include "solver/pendulum_model.cuh"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr int kStages = 48;

        const SolverField &named(const Solver &solver, const std::string &name)
        {
            const SolverFields &all = solver.get_fields();
            for (int f = 0; f < all.count; ++f)
                if (name == all.fields[f].name) return all.fields[f];
            throw std::invalid_argument(name);
        }

        std::vector<double> read(const Solver &solver, const std::string &name)
        {
            const SolverField &field = named(solver, name);
            std::vector<double> values(fieldBytes(field) / sizeof(double));
            solver.read(field, values.data());
            return values;
        }

        SqpSettings settings()
        {
            SqpSettings chosen;
            chosen.krylov_tolerance = 1e-7;
            chosen.gains = true;
            return chosen;
        }
    } // namespace

    TEST(CpuSolver, LoadedLibraryMatchesPrecompiledBits)
    {
        for (int batch : {1, 5})
        {
            std::vector<double> horizons(batch, 5.0), initial_states, controls(std::size_t(batch) * kStages),
                stage_parameters(controls.size(), 1.5), terminal_parameters(batch, 1.0);
            for (int b = 0; b < batch; ++b)
            {
                initial_states.insert(initial_states.end(), {3.0 - 0.4 * b, 0.1 * b});
                for (int i = 0; i < kStages; ++i) controls[std::size_t(b) * kStages + i] = 0.3 * std::sin(0.2 * i + b);
            }

            const HostLegendre legendre(kStages, 2);
            cpu::CpuNewtonSqp<Problem, 2, 16, ResolventStep, float> precompiled(
                legendre.geometry(), legendre.tables(), batch, settings(),
                {kStages, stage_parameters.data(), terminal_parameters.data()}, 2);
            const auto &a = precompiled.get_storage();
            std::copy(horizons.begin(), horizons.end(), a.horizons);
            std::copy(initial_states.begin(), initial_states.end(), a.initial_states.data);
            std::copy(controls.begin(), controls.end(), a.controls.data);
            precompiled.run();

            CpuSolver loaded(PENDULUM_LIBRARY, {2, 1, 1, kStages, batch}, {}, settings(), 2);
            loaded.write(named(loaded, "horizons"), horizons.data());
            loaded.write(named(loaded, "initial_states"), initial_states.data());
            loaded.write(named(loaded, "controls"), controls.data());
            loaded.write(named(loaded, "stage_parameters"), stage_parameters.data());
            loaded.write(named(loaded, "terminal_parameters"), terminal_parameters.data());
            loaded.run();

            const std::vector<double> states = read(loaded, "states"), chart = read(loaded, "chart");
            EXPECT_TRUE(std::equal(states.begin(), states.end(), a.states.data));
            EXPECT_TRUE(std::equal(chart.begin(), chart.end(), precompiled.get_chart().nodal));
            EXPECT_GT(*std::max_element(chart.begin(), chart.end()), 0.0);
        }
    }

    TEST(CpuSolver, ErrorsCrossTheLibraryBoundary)
    {
        SqpSettings impossible = settings();
        impossible.krylov_tolerance = 1e-17;
        EXPECT_THROW(CpuSolver(PENDULUM_LIBRARY, {2, 1, 1, kStages, 1}, {}, impossible, 1), std::invalid_argument);
        EXPECT_THROW(CpuSolver("/no/such/library.so", {2, 1, 1, kStages, 1}, {}, settings(), 1), std::runtime_error);
    }
} // namespace sre
