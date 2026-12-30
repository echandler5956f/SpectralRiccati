#pragma once

#include "sre/collocation/node_geometry.hpp"
#include "sre/cpu/mapping/cpu_mapping.hpp"
#include "sre/cpu/runtime/floating_point_scopes.hpp"
#include "sre/cpu/runtime/host_arrays.hpp"
#include "sre/cpu/runtime/thread_team.hpp"
#include "sre/cpu/sqp/host_lattice_tables.hpp"
#include "sre/krylov/fgmres_limits.hpp"
#include "sre/legendre/dense_product_tables.hpp"
#include "sre/sqp/newton_solve.cuh"

#include <algorithm>
#include <cstddef>

namespace sre::cpu
{
    // Single-problem CPU solves parallelize light phases and chunked temporal scans once 2N * s reaches
    // kSharedFieldEntries.
    inline constexpr long kSharedFieldEntries = 1L << 14;
    inline constexpr int kSharedScanChunk = 16;

    // CpuNewtonSqp executes Algorithm 3 in host memory, parallelizing across inter-node views for a single problem and
    // across whole problems for a batch.
    template <class P, int Rho, int Depth, class Step, class LatticeReal = double, class K = double>
    class CpuNewtonSqp
    {
    public:
        static_assert(IsOptimalControlProblem<P>);
        static constexpr int N = P::State, M = P::Control;

        CpuNewtonSqp(const NodeGeometry &geometry, const DenseProductTables &tables, int batch,
                     const SqpSettings &settings, const typename P::Data &data, int threads)
            : weights_(geometry.weights), batch_(batch), settings_(settings), data_(data),
              team_(batch == 1 ? threads : std::min(threads, batch)),
              shares_light_phases_(batch == 1 && threads > 1 && 2L * N * geometry.stages >= kSharedFieldEntries),
              transform_(tables),
              tables_(geometry, batch, shares_light_phases_ ? kSharedScanChunk : geometry.stages + 1),
              arrays_(arraysShape(geometry.stages), batch),
              control_(SqpControl{historyRows(settings.max_iterations)}, batch), krylov_(krylovShape(), batch)
        {
            requireFgmresTolerance<K>(settings.krylov_tolerance);
            std::fill_n(krylov_.get_arrays().tolerances, batch, K(settings.krylov_tolerance));
        }

        const SqpArrays<N, M, K> &get_storage() const { return arrays_.get_arrays().sqp; }
        const ChartArrays<N, M> &get_chart() const { return arrays_.get_arrays().chart; }
        const SqpControl &get_control() const { return control_.get_arrays(); }
        const SqpResults &get_results() const { return get_control().results; }

        // Callers may open a Session before run() to wake worker threads while problem inputs are being staged.
        ThreadTeam::Session openSession() { return ThreadTeam::Session(team_); }

        void run()
        {
            const FlushSubnormals flush;
            const ThreadTeam::Session session(team_);
            const SqpState<N, M, K> state{get_storage(), get_control(), settings_, weights_, 0};
            const Fgmres<K> krylov{krylov_.get_arrays(), settings_.krylov_max_iterations};
            const auto solve =
                newtonSolve<P, Depth, Step>(data_, state, tables_.tables(), arrays_.get_arrays(), krylov);
            std::fill_n(get_results().history, historyEntries(), 0.0);
            if (batch_ == 1)
            {
                CpuMapping map(transform_, &team_, shares_light_phases_);
                return solve(map);
            }
            team_.run(batch_,
                      [&](int, int problem)
                      {
                          CpuMapping map(transform_, nullptr);
                          solve.from(problem)(map);
                      });
        }

    private:
        using Arrays = NewtonArrays<N, M, Rho, LatticeReal, K>;

        Arrays arraysShape(int stages) const
        {
            const long upper_items = tables_.get_plan().upper_items;
            return {
                {stages}, {stages + 1, upper_items}, {stages, upper_items}, {stages}, {settings_.gains ? stages : 0}};
        }
        FgmresArrays<K> krylovShape() const
        {
            const long length = 2L * N * get_storage().stages;
            requireFgmresShape<K>(length, settings_.krylov_cycle_length);
            return {length, batch_ * length, settings_.krylov_cycle_length};
        }
        std::size_t historyEntries() const
        {
            return std::size_t(batch_) * historyRows(settings_.max_iterations) * HistoryWidth;
        }

        const double *weights_;
        int batch_;
        SqpSettings settings_;
        typename P::Data data_;
        ThreadTeam team_;
        bool shares_light_phases_;
        RowTransform transform_;
        HostLatticeTables<LatticeReal, Rho, Depth> tables_;
        HostArrays<Arrays> arrays_;
        HostArrays<SqpControl> control_;
        HostArrays<FgmresArrays<K>> krylov_;
    };
} // namespace sre::cpu
