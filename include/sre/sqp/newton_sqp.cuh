#pragma once

#include "sre/collocation/node_geometry.hpp"
#include "sre/gains/chart_phases.cuh"
#include "sre/gains/rational_chart.cuh"
#include "sre/krylov/fgmres_storage.cuh"
#include "sre/lattice/spectral_riccati_lattice.cuh"
#include "sre/mapping/grid_mapping.cuh"
#include "sre/problem/stage_model.hpp"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/captured_graph.hpp"
#include "sre/sqp/newton_arrays.cuh"
#include "sre/sqp/newton_solve.cuh"

#include <memory>
#include <vector>

namespace sre
{
    // NewtonSqp implements the batched device-resident Spectral Newton-Krylov SQP solver of Algorithm 3.
    // GridMapping either fuses each problem's entire SQP loop onto one thread block or launches grid-wide phases across
    // active members. Capturing the pipeline once executes a complete batched solve in a single CUDA Graph launch.
    // Setting Batched to false skips instantiating the block-fused kernel in single-problem binaries, cutting compile
    // time sharply.
    template <class P, int Rho, int Depth, class Step, class LatticeReal = double, class K = double,
              bool Batched = true>
    class NewtonSqp
    {
    public:
        static_assert(IsOptimalControlProblem<P>);
        static constexpr int N = P::State, M = P::Control, Pair = 2 * N;

        NewtonSqp(const NodeGeometry &geometry, const LegendreTransform &transform, int batch,
                  const SqpSettings &settings, const typename P::Data &data)
            : geometry_(geometry), batch_(batch), stages_(geometry.stages), settings_(settings), data_(data),
              map_(batch, transform), arrays_(SqpArrays<N, M, K>{geometry.stages}, batch),
              control_(SqpControl{historyRows(settings.max_iterations)}, batch),
              collocation_scratch_(CollocationScratch<N, K>{geometry.stages}, batch), lattice_(geometry, batch),
              fgmres_(batch, long(Pair) * geometry.stages, settings.krylov_cycle_length),
              krylov_(fgmres_.solver(settings.krylov_max_iterations, settings.krylov_tolerance)),
              chart_(settings.gains ? std::make_unique<RationalChart<N, M>>(batch, geometry.stages) : nullptr)
        {
        }

        const SqpArrays<N, M, K> &get_storage() const { return arrays_.get_arrays(); }
        const LatticeArrays<N, Rho, FieldReal<LatticeReal>> &get_lattice() const { return lattice_.get_arrays(); }
        const RationalChart<N, M> &get_chart() const { return *chart_; }
        const SqpResults &get_results() const { return control_.get_arrays().results; }
        std::vector<double> downloadHistory() const { return download(get_results().history, historyEntries()); }
        std::vector<int> downloadIterations() const { return download(get_results().iterations, batch_); }

        void run(cudaStream_t stream)
        {
            if (!graph_) graph_ = std::make_unique<CapturedGraph>(stream, [&](cudaStream_t s) { record(s); });
            graph_->launch(stream);
        }

        void record(cudaStream_t stream)
        {
            const SqpState<N, M, K> state{get_storage(), control_.get_arrays(), settings_, geometry_.weights, 0};
            const NewtonArrays<N, M, Rho, LatticeReal, K> arrays{
                get_storage(), lattice_.get_arrays(), lattice_.get_scratch(), collocation_scratch_.get_arrays(),
                chart_ ? chart_->get_arrays() : ChartArrays<N, M>{}};
            const auto solve = newtonSolve<P, Depth, Step>(data_, state, lattice_.tables(), arrays, krylov_);
            SRE_CUDA(cudaMemsetAsync(get_results().history, 0, historyEntries() * sizeof(double), stream));
            map_.on(stream, {},
                    [&]
                    {
                        if constexpr (Batched) map_.problems(solve);
                        else solve(map_);
                    });
        }

    private:
        std::size_t historyEntries() const
        {
            return std::size_t(batch_) * historyRows(settings_.max_iterations) * HistoryWidth;
        }

        NodeGeometry geometry_;
        int batch_;
        int stages_;
        SqpSettings settings_;
        typename P::Data data_;
        GridMapping map_;
        BatchStorage<SqpArrays<N, M, K>> arrays_;
        BatchStorage<SqpControl> control_;
        BatchStorage<CollocationScratch<N, K>> collocation_scratch_;
        SpectralRiccatiLattice<N, Rho, Depth, Step, LatticeReal, K> lattice_;
        FgmresStorage<K> fgmres_;
        Fgmres<K> krylov_;
        std::unique_ptr<RationalChart<N, M>> chart_;
        std::unique_ptr<CapturedGraph> graph_;
    };
} // namespace sre
