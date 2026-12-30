#include "runtime_solver.hpp"

#include "make_solver.hpp"

#include "sre/banded/superblock_geometry.hpp"
#include "sre/linalg/double_float.hpp"
#include "sre/runtime/cuda_check.hpp"
#include "sre/sqp/sqp_results.hpp"
#include "sre/team/inverse_memory.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace sre
{
    namespace
    {
        std::string qualified(const std::string &real) { return real == "DoubleFloat" ? "sre::DoubleFloat" : real; }

        struct ProgramNames
        {
            std::string stencils, measure, record;

            explicit ProgramNames(const SolverOptions &options)
            {
                const std::string modes = std::to_string(options.view_modes),
                                  reals = qualified(options.lattice_real) + ", " + qualified(options.krylov_real) + ">";
                stencils = "sre::viewStencilsKernel<" + modes + ">";
                measure = "sre::measureSolver<sre::Problem, " + modes + ", " + reals;
                record = "sre::recordSolver<sre::Problem, " + modes + ", " + std::to_string(options.view_depth) + ", " +
                         reals;
            }
        };

        const void *compiled(ProblemKernels &kernels, const std::string &expression)
        {
            kernels.require({expression});
            return kernels.get(expression);
        }

        template <class... Arguments>
        void launchOnce(const void *kernel, Arguments... arguments)
        {
            cudaLaunchConfig_t config = {};
            config.gridDim = config.blockDim = dim3(1);
            void *addresses[] = {&arguments...};
            SRE_CUDA(cudaLaunchKernelExC(&config, kernel, addresses));
            SRE_CUDA(cudaDeviceSynchronize());
        }

        NodeGeometry geometryOf(const GaussLegendreRule &rule)
        {
            return {rule.get_stage_count(), rule.get_nodes(), rule.get_complements(), rule.get_weights(),
                    rule.get_view_widths()};
        }
    } // namespace

    template <class LatticeReal, class K>
    RuntimeSolver<LatticeReal, K>::RuntimeSolver(ProblemKernels &kernels, const ProblemSizes &sizes,
                                                 const SolverOptions &options, const SqpSettings &settings)
        : sizes_(sizes), settings_(settings), rule_(sizes.stages),
          transform_(makeLegendreTransform<K>(rule_, options.view_modes)),
          lattice_(compiled(kernels, ProgramNames(options).stencils), geometryOf(rule_), sizes.batch,
                   options.view_modes, options.view_depth),
          control_(SqpControl{historyRows(settings.max_iterations)}, sizes.batch),
          krylov_(sizes.batch, 2L * sizes.states * sizes.stages, settings.krylov_cycle_length),
          stage_parameters_(std::size_t(sizes.batch) * sizes.parameters * sizes.stages),
          terminal_parameters_(std::size_t(sizes.batch) * sizes.parameters), grid_(sizes.batch, *transform_)
    {
        const ProgramNames names(options);
        const SolverInputs<LatticeReal, K> in = inputs();
        DeviceBuffer<std::size_t> bytes(1);
        launchOnce(compiled(kernels, names.measure), in, bytes.data());
        memory_ = DeviceBuffer<char>(bytes.download()[0]);
        SRE_CUDA(cudaMemset(memory_.data(), 0, memory_.size()));

        DeviceBuffer<SolverFields> fields(1);
        DeviceBuffer<LaunchRecord> device_record(1);
        launchOnce(compiled(kernels, names.record), in, memory_.data(), fields.data(), device_record.data());
        fields_ = fields.download()[0];
        auto record = std::make_unique<LaunchRecord>();
        SRE_CUDA(cudaMemcpy(record.get(), device_record.data(), sizeof(LaunchRecord), cudaMemcpyDeviceToHost));
        replay_ = std::make_unique<LaunchReplay>(std::move(record), kernels, grid_, options.fused_batches);
        SRE_CUDA(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }

    template <class LatticeReal, class K>
    RuntimeSolver<LatticeReal, K>::~RuntimeSolver()
    {
        cudaStreamDestroy(stream_);
    }

    template <class LatticeReal, class K>
    SolverInputs<LatticeReal, K> RuntimeSolver<LatticeReal, K>::inputs()
    {
        return {settings_,
                geometryOf(rule_),
                {sizes_.stages, stage_parameters_.data(), terminal_parameters_.data()},
                lattice_.tables(),
                control_.get_arrays(),
                krylov_.solver(settings_.krylov_max_iterations, settings_.krylov_tolerance),
                transform_->get_dense_tables()};
    }

    template <class LatticeReal, class K>
    void RuntimeSolver<LatticeReal, K>::run()
    {
        if (!graph_) graph_ = std::make_unique<CapturedGraph>(stream_, [&](cudaStream_t s) { record(s); });
        graph_->launch(stream_);
        SRE_CUDA(cudaStreamSynchronize(stream_));
    }

    template <class LatticeReal, class K>
    void RuntimeSolver<LatticeReal, K>::read(const SolverField &field, void *host) const
    {
        SRE_CUDA(cudaMemcpy(host, field.data, fieldBytes(field), cudaMemcpyDeviceToHost));
    }

    template <class LatticeReal, class K>
    void RuntimeSolver<LatticeReal, K>::write(const SolverField &field, const void *values)
    {
        SRE_CUDA(cudaMemcpy(field.data, values, fieldBytes(field), cudaMemcpyDefault));
    }

    template <class LatticeReal, class K>
    void RuntimeSolver<LatticeReal, K>::record(cudaStream_t stream)
    {
        const std::size_t entries = std::size_t(sizes_.batch) * historyRows(settings_.max_iterations) * HistoryWidth;
        SRE_CUDA(cudaMemsetAsync(control_.get_arrays().results.history, 0, entries * sizeof(double), stream));
        grid_.on(stream, {}, [&] { replay_->play(grid_); });
    }

    std::unique_ptr<Solver> makeSolver(ProblemKernels &kernels, const ProblemSizes &sizes, const SolverOptions &options,
                                       const SqpSettings &settings)
    {
        const std::string reals = options.lattice_real + " in " + options.krylov_real;
        if (reals == "double in double")
            return std::make_unique<RuntimeSolver<double, double>>(kernels, sizes, options, settings);
        if (reals == "DoubleFloat in double")
            return std::make_unique<RuntimeSolver<DoubleFloat, double>>(kernels, sizes, options, settings);
        if (reals == "float in double")
            return std::make_unique<RuntimeSolver<float, double>>(kernels, sizes, options, settings);
        if (reals == "float in float")
            return std::make_unique<RuntimeSolver<float, float>>(kernels, sizes, options, settings);
        throw std::invalid_argument("no solver runs a lattice of " + reals + " Krylov fields");
    }

    int largestState(const SolverOptions &options)
    {
        const std::size_t lattice_scalar = options.lattice_real == "float" ? sizeof(float) : sizeof(double);
        return std::min(largestInverse(lattice_scalar) / superblockModes(options.view_modes),
                        largestInverse(sizeof(double)));
    }
} // namespace sre
