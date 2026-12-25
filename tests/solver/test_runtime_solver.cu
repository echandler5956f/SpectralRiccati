#include "make_solver.hpp"
#include "problem_kernels.hpp"
#include "solver.hpp"

#include "sre/chain/chain_steps.cuh"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/legendre/legendre_transform.hpp"
#include "sre/problem/pointwise_problem.cuh"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/device_buffer.hpp"
#include "sre/sqp/newton_sqp.cuh"

#include "pendulum_model.cuh"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr double kHorizon = 5.0;

        struct Start
        {
            std::vector<double> horizons, initial_states, controls, stage_parameters, terminal_parameters;

            Start(int batch, int stages)
                : horizons(batch, kHorizon), controls(std::size_t(batch) * stages),
                  stage_parameters(std::size_t(batch) * stages), terminal_parameters(batch, 1.0)
            {
                for (int b = 0; b < batch; ++b)
                {
                    initial_states.push_back(3.0 - 0.4 * b);
                    initial_states.push_back(0.1 * b);
                    for (int i = 0; i < stages; ++i)
                    {
                        controls[std::size_t(b) * stages + i] = 0.3 * std::sin(0.2 * i + b);
                        stage_parameters[std::size_t(b) * stages + i] = 1.0 + 0.5 * b;
                    }
                }
            }
        };

        std::string modelSource()
        {
            std::ifstream file(MODEL_FILE);
            return {std::istreambuf_iterator<char>(file), {}};
        }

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
            std::size_t count = 1;
            for (int k = 0; k < field.rank; ++k) count *= field.extents[k];
            return download(static_cast<const double *>(field.data), count);
        }

        // Because nvcc and NVRTC share NVIDIA's device code generator, identical headers and models must produce
        // bit-identical iterates.
        template <class LatticeReal, int Depth>
        void expectSameBits(const char *lattice_real, int batch, int stages)
        {
            const Start start(batch, stages);
            SqpSettings settings;
            settings.krylov_tolerance = 1e-7;
            settings.gains = true;

            const GaussLegendreRule rule(stages);
            const auto transform = makeLegendreTransform(rule, 2);
            const NodeGeometry geometry{stages, rule.get_nodes(), rule.get_complements(), rule.get_weights(),
                                        rule.get_view_widths()};
            DeviceBuffer<double> stage_parameters(start.stage_parameters), terminal(start.terminal_parameters);
            NewtonSqp<Problem, 2, Depth, ResolventStep, LatticeReal> precompiled(
                geometry, *transform, batch, settings, {stages, stage_parameters.data(), terminal.data()});
            const SqpArrays<2, 1, double> &a = precompiled.get_storage();
            upload(a.horizons, start.horizons);
            upload(a.initial_states.data, start.initial_states);
            upload(a.controls.data, start.controls);
            cudaStream_t stream;
            SRE_CUDA(cudaStreamCreate(&stream));
            precompiled.run(stream);
            SRE_CUDA(cudaStreamSynchronize(stream));

            const std::filesystem::path cache = std::filesystem::path(testing::TempDir()) / "sre_kernels";
            ProblemKernels kernels({modelSource(), ""}, {{INCLUDE_DIRECTORY}, currentComputeCapability()}, cache);
            SolverOptions options;
            options.view_depth = Depth;
            options.lattice_real = lattice_real;
            const std::unique_ptr<Solver> solver = makeSolver(kernels, {2, 1, 1, stages, batch}, options, settings);
            upload(static_cast<double *>(named(*solver, "horizons").data), start.horizons);
            upload(static_cast<double *>(named(*solver, "initial_states").data), start.initial_states);
            upload(static_cast<double *>(named(*solver, "controls").data), start.controls);
            upload(static_cast<double *>(named(*solver, "stage_parameters").data), start.stage_parameters);
            upload(static_cast<double *>(named(*solver, "terminal_parameters").data), start.terminal_parameters);
            solver->run();

            EXPECT_EQ(read(*solver, "states"), download(a.states.data, 2ul * batch * stages));
            EXPECT_EQ(read(*solver, "controls"), download(a.controls.data, 1ul * batch * stages));
            EXPECT_EQ(read(*solver, "history"), precompiled.downloadHistory());
            EXPECT_EQ(read(*solver, "chart"), download(precompiled.get_chart().get_nodal(), 6ul * batch * stages));
            SRE_CUDA(cudaStreamDestroy(stream));
        }
    } // namespace

    TEST(RuntimeSolver, SingleSolveMatchesPrecompiledBits) { expectSameBits<double, 16>("double", 1, 96); }
    TEST(RuntimeSolver, LongHorizonMatchesPrecompiledBits) { expectSameBits<double, 16>("double", 1, 4096); }
    TEST(RuntimeSolver, FusedBatchMatchesPrecompiledBits) { expectSameBits<float, 2>("float", 8, 48); }
} // namespace sre
