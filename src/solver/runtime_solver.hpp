#pragma once

#include "launch_replay.hpp"
#include "problem_kernels.hpp"
#include "solver.hpp"

#include "sre/krylov/fgmres_storage.cuh"
#include "sre/lattice/lattice_resources.cuh"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/legendre/legendre_transform.hpp"
#include "sre/mapping/grid_launches.cuh"
#include "sre/recording/solver_program.cuh"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/captured_graph.hpp"
#include "sre/runtime/device_buffer.hpp"
#include "sre/sqp/sqp_control.hpp"

#include <cuda_runtime.h>

#include <memory>

namespace sre
{
    // RuntimeSolver runs Algorithm 3 on the GPU when state and control dimensions are known only at runtime, as from
    // Python. It runs the single-thread kernels in solver_program.cuh to size memory and record the solver's phases,
    // then captures that replay as a CUDA Graph on the first solve.
    template <class LatticeReal, class K>
    class RuntimeSolver final : public Solver
    {
    public:
        RuntimeSolver(ProblemKernels &kernels, const ProblemSizes &sizes, const SolverOptions &options,
                      const SqpSettings &settings);
        ~RuntimeSolver() override;

        void run() override;
        const SolverFields &get_fields() const override { return fields_; }
        bool onGpu() const override { return true; }
        void read(const SolverField &field, void *host) const override;
        void write(const SolverField &field, const void *values) override;

    private:
        SolverInputs<LatticeReal, K> inputs();
        void record(cudaStream_t stream);

        ProblemSizes sizes_;
        SqpSettings settings_;
        GaussLegendreRule rule_;
        std::unique_ptr<LegendreTransform> transform_;
        LatticeResources<LatticeReal> lattice_;
        BatchStorage<SqpControl> control_;
        FgmresStorage<K> krylov_;
        DeviceBuffer<double> stage_parameters_, terminal_parameters_;
        DeviceBuffer<char> memory_;
        SolverFields fields_;
        GridLaunches grid_;
        std::unique_ptr<LaunchReplay> replay_;
        cudaStream_t stream_;
        std::unique_ptr<CapturedGraph> graph_;
    };
} // namespace sre
