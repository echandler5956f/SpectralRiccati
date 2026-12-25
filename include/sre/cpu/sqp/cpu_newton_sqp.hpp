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
#include <vector>

namespace sre::cpu
{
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
              team_(batch == 1 ? threads : std::min(threads, batch)), tables_(geometry, batch),
              arrays_(arraysShape(geometry.stages), batch),
              control_(SqpControl{historyRows(settings.max_iterations)}, batch), krylov_(krylovShape(), batch),
              transforms_(batch == 1 ? 1 : team_.size(), RowTransform(tables))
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
                CpuMapping map(transforms_[0], &team_);
                return solve(map);
            }
            team_.run(batch_,
                      [&](int worker, int problem)
                      {
                          CpuMapping map(transforms_[worker], nullptr);
                          solve.from(problem)(map);
                      });
        }

    private:
        using Arrays = NewtonArrays<N, M, Rho, LatticeReal, K>;

        // Single-chunk temporal scans span the entire horizon sequentially, requiring zero multi-level scan scratch.
        Arrays arraysShape(int stages) const
        {
            return {{stages}, {stages + 1, 0}, {stages, 0}, {stages}, {settings_.gains ? stages : 0}};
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
        HostLatticeTables<LatticeReal, Rho, Depth> tables_;
        HostArrays<Arrays> arrays_;
        HostArrays<SqpControl> control_;
        HostArrays<FgmresArrays<K>> krylov_;
        std::vector<RowTransform> transforms_;
    };
} // namespace sre::cpu
