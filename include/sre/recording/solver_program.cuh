#pragma once

#include "sre/collocation/node_geometry.hpp"
#include "sre/krylov/fgmres.cuh"
#include "sre/lattice/lattice_phases.cuh"
#include "sre/lattice/view_stencil_kernel.cuh"
#include "sre/legendre/dense_product_tables.hpp"
#include "sre/problem/pointwise_problem.cuh"
#include "sre/recording/launch_record.hpp"
#include "sre/recording/launch_recorder.cuh"
#include "sre/recording/list_fields.hpp"
#include "sre/recording/solver_fields.hpp"
#include "sre/runtime/batch_arrays.hpp"
#include "sre/sqp/newton_arrays.cuh"
#include "sre/sqp/newton_solve.cuh"
#include "sre/sqp/sqp_control.hpp"
#include "sre/sqp/sqp_results.hpp"
#include "sre/sqp/sqp_settings.hpp"

#include <cstddef>

namespace sre
{
    template <class LatticeReal, class K>
    struct SolverInputs
    {
        SqpSettings settings;
        NodeGeometry geometry;
        ProblemParameters parameters;
        LatticeTables<LatticeReal> lattice;
        SqpControl control;
        Fgmres<K> krylov;
        DenseProductTables tables;
    };

    template <class P, int Rho, class LatticeReal, class K>
    SRE_HD NewtonArrays<P::State, P::Control, Rho, LatticeReal, K> solverShape(const SolverInputs<LatticeReal, K> &in)
    {
        const LatticeShape &shape = in.lattice.shape;
        const long upper_items = in.lattice.levels.get().upper_items;
        return {{shape.stages},
                {shape.views, upper_items},
                {shape.stages, upper_items},
                {shape.stages},
                {in.settings.gains ? shape.stages : 0}};
    }

    // NVRTC knows the problem's compile-time dimensions while the host does not. We launch measureSolver on one thread
    // to ask how many bytes the solver arena needs, then launch recordSolver on one thread to list the named buffers
    // and dry-run newtonSolve into a LaunchRecord that the host can compile and replay.
    template <class P, int Rho, class LatticeReal, class K>
    __global__ void measureSolver(SolverInputs<LatticeReal, K> in, std::size_t *bytes)
    {
        *bytes = arrayBytes(solverShape<P, Rho>(in), in.lattice.shape.batch);
    }

    template <class P, int Rho, int Depth, class LatticeReal, class K>
    __global__ void recordSolver(SolverInputs<LatticeReal, K> in, char *memory, SolverFields *fields,
                                 LaunchRecord *record)
    {
        const auto arrays = arraysAt(solverShape<P, Rho>(in), memory, in.lattice.shape.batch);
        listFields<P>(*fields, in.lattice.shape.batch, in.geometry, in.parameters, in.control, arrays.sqp,
                      arrays.chart);
        LaunchRecorder recorder(record, in.tables);
        const SqpState<P::State, P::Control, K> state{arrays.sqp, in.control, in.settings, in.geometry.weights, 0};
        recorder.problems(newtonSolve<P, Depth>(in.parameters, state, in.lattice, arrays, in.krylov));
    }
} // namespace sre
