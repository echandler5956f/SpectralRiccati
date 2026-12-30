#pragma once

#include "sre/banded/banded_view_team.cuh"
#include "sre/collocation/collocation_kernels.cuh"
#include "sre/lattice/affine_sweep.cuh"
#include "sre/lattice/lattice_solve_kernels.cuh"
#include "sre/lattice/lattice_storage.hpp"
#include "sre/lattice/scan_policies.cuh"
#include "sre/lattice/view_depths.cuh"
#include "sre/lattice/view_factor_kernels.cuh"
#include "sre/legendre/dense_product_tables.hpp"
#include "sre/linalg/double_float.hpp"
#include "sre/mapping/mapping.hpp"
#include "sre/runtime/batch_arrays.hpp"
#include "sre/runtime/field_runs.cuh"
#include "sre/scan/recursive_scan.cuh"
#include "sre/team/team_width.hpp"

namespace sre
{
    template <class Real>
    struct LatticeTables
    {
        LatticeShape shape;
        ScanLevels levels;
        const double *view_widths;
        const int *stencil_first;
        const double *stencil_weights;
        const Real *legendre_operators;
        const float *depth_bounds;
    };

    // LatticePhases implements the Spectral Riccati lattice T of Algorithm 2.
    // Factorization certifies each view's truncation depth, condenses every view in degree, and runs the time scans,
    // accumulating each view's reduced-Hessian Morse index contribution under Assumption 2.
    // Per-residual solves in apply evaluate rate_modes = T residual_modes (lines 8-12) in FieldReal<Real> so
    // DoubleFloat factorizations avoid float-pair conversions during Krylov sweeps.
    template <int N, int Rho, int Depth, class Step, class Real = double, class KrylovReal = double>
    struct LatticePhases
    {
        static constexpr int Pair = 2 * N;
        using Field = FieldReal<Real>;
        static constexpr int ViewWidth = TeamWidthFor<N, Real>;
        static constexpr int VectorWidth = TeamWidthFor<N, Field>;
        static constexpr int AffineWidth = AffineSweepWidth<N>;
        static constexpr int CondenseWidth = BandedViewTeamWidth<N, Rho>;
        using Condense = CondenseViews<Real, Step, N, Rho, Depth, SuperblockPadding<CondenseWidth>, KrylovReal>;
        using Certify = CertifyDepths<Real, N, Rho, Depth, KrylovReal>;

        LatticeTables<Real> tables;
        LatticeArrays<N, Rho, Field> a;
        LatticeScratch<N, Rho, Field, KrylovReal> scratch;
        const KrylovReal *nodal_hamiltonians;
        const double *horizons, *terminal_hessians;
        // Rational gains need the forward Kalman covariance scan Sigma_j in Algorithm 2 (line 6), which filter enables.
        bool filter;

        SRE_HD LatticePhases from(long b) const
        {
            LatticePhases phases = *this;
            phases.a = fromProblem(a, b);
            phases.scratch = fromProblem(scratch, b);
            phases.nodal_hamiltonians += b * PackedHamiltonianSize<N> * tables.shape.stages;
            phases.horizons += b;
            phases.terminal_hessians += b * TriangleSize<N>;
            return phases;
        }

        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void factor(Map &map) const
        {
            const ViewFields<Real, N, Rho, KrylovReal> fields{
                tables.shape,         tables.view_widths,     horizons,  nodal_hamiltonians,
                tables.stencil_first, tables.stencil_weights, a.triples, a.forcing_maps};
            if constexpr (FixedCandidateDepths<Rho, Depth>::Size > 1)
                map.template spreadItems<kWarpLanes>(tables.shape.views,
                                                     Certify{fields, {tables.depth_bounds}, a.candidates});
            map.template spreadItems<CondenseWidth>(tables.shape.views,
                                                    Condense{fields, tables.legendre_operators, a.candidates});
            aggregate<ViewWidth>(map, tables.levels, triples(a.value_hessians, a.value_levels));
            typename Map::Fork kalman{};
            if (filter)
                kalman = map.fork(
                    [&]
                    {
                        sweep<ViewWidth>(map, tables.levels,
                                         KalmanSweep<Real, N>{triples(a.filter_covariances, a.filter_levels)});
                    });
            sweep<ViewWidth>(
                map, tables.levels,
                RiccatiSweep<Real, N>{triples(a.value_hessians, a.value_levels), terminal_hessians, a.morse_indices});
            map.template spreadItems<ViewWidth>(
                tables.shape.views, ViewTransitions<Real, N>{tables.shape, a.triples, a.value_hessians, a.resolvents,
                                                             a.transitions, a.authorities, a.morse_indices});
            aggregate<ViewWidth>(map, tables.levels, products<Real>());
            if (filter) map.join(kalman);
        }

        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void apply(Map &map, const KrylovReal *residual_modes, KrylovReal *rate_modes) const
        {
            map.transform(Product::ViewProjection, residual_modes, scratch.local_forcing.data, Pair);
            map.template lightItems<VectorWidth>(tables.shape.views,
                                                 ViewForcing<Field, Rho, N, KrylovReal>{
                                                     tables.shape, tables.view_widths, horizons, scratch.local_forcing,
                                                     a.forcing_maps, a.value_hessians, a.transitions, a.resolvents,
                                                     scratch.gradient_offsets, scratch.state_offsets});
            foldAndSweep<AffineWidth>(map, tables.levels, affine<true>(scratch.gradient_offsets, scratch.gradients));
            map.template lightItems<VectorWidth>(
                tables.shape.views,
                StateOffsets<Field, N>{tables.shape, a.authorities, scratch.gradients, scratch.state_offsets});
            foldAndSweep<AffineWidth>(map, tables.levels, affine<false>(scratch.state_offsets, scratch.states));
            KrylovReal *nodal_pairs = scratch.local_forcing.data, *product_modes = scratch.local_forcing.data;
            map.template lightItems<VectorWidth>(
                tables.shape.stages,
                NodalPairs<Field, N, KrylovReal>{
                    tables.shape, scratch.states, scratch.gradients, a.value_hessians, {nodal_pairs}});
            map.threads(long(Pair) * tables.shape.stages,
                        NodalProduct<N, KrylovReal>{tables.shape.stages, nodal_hamiltonians, nodal_pairs, nullptr,
                                                    nullptr, scratch.nodal_rates.data});
            map.transform(Product::Analysis, scratch.nodal_rates.data, product_modes, Pair);
            const long length = long(Pair) * tables.shape.stages;
            map.threads(fieldRuns<KrylovReal>(length),
                        Sum<KrylovReal>{length, residual_modes, product_modes, rate_modes});
        }

    private:
        SRE_HD TripleLevels<Real, N> triples(ViewField<Field, TriangleSize<N>> values,
                                             ViewField<Field, TriangleSize<N>> value_levels) const
        {
            return {{a.triples.data, a.triple_levels.data, TripleSize<N>},
                    {values.data, value_levels.data, TriangleSize<N>}};
        }
        template <class R>
        SRE_HD TransitionProducts<R, N> products() const
        {
            return {{a.transitions.data, a.transition_levels.data, N * N}};
        }
        template <bool Backward>
        SRE_HD AffineSweep<Field, N, Backward> affine(ViewField<Field, N> offsets, ViewField<Field, N> values) const
        {
            return {products<Field>(),
                    {offsets.data, scratch.offset_levels.data, N},
                    {values.data, scratch.sweep_levels.data, N}};
        }
    };
} // namespace sre
