#pragma once

#include "sre/linalg/field.hpp"
#include "sre/linalg/packed.hpp"
#include "sre/runtime/batch_arrays.hpp"
#include "sre/scan/scan_plan.hpp"

namespace sre
{
    struct LatticeShape
    {
        int batch;
        int stages;
        int views;

        LatticeShape(int batch_count, int stage_count) : batch(batch_count), stages(stage_count), views(stage_count + 1)
        {
        }
    };

    template <int N>
    inline constexpr int TripleSize = N * N + 2 * TriangleSize<N>;

    template <int N, int Rho>
    inline constexpr int ForcingMapSize = 4 * N * N * Rho;

    // Radix four balances sequential chunk work against scan tree height across short horizons and million-stage grids.
    inline constexpr int kScanChunk = 4;

    template <int N, int Rho, class F>
    struct LatticeArrays
    {
        int views;
        long upper_items;

        // Storing forcing_maps and resolvents transposed lets per-residual sweeps read them row-contiguously.
        StateViewField<N, F, ForcingMapSize<N, Rho>> forcing_maps;
        StateViewField<N, F, TripleSize<N>> triples, triple_levels;
        StateViewField<N, F, TriangleSize<N>> value_hessians, filter_covariances, value_levels, filter_levels;
        StateViewField<N, F, N * N> resolvents, transitions, transition_levels;
        StateViewField<N, F, TriangleSize<N>> authorities;
        long long *morse_indices;
        int *candidates;

        template <class Visit>
        SRE_HD void forEachArray(Visit &&visit)
        {
            visitFields(visit, views, forcing_maps, triples, value_hessians, filter_covariances, resolvents,
                        transitions, authorities);
            visitFields(visit, upper_items, triple_levels, value_levels, filter_levels, transition_levels);
            visit(morse_indices, 1L);
            visit(candidates, long(views));
        }
    };

    template <int N, int Rho, class F, class KrylovReal>
    struct LatticeScratch
    {
        int stages;
        long upper_items;

        ItemField<KrylovReal, 2 * N * Rho> local_forcing;
        StateViewField<N, F, N> gradient_offsets, state_offsets, gradients, states, offset_levels, sweep_levels;
        ItemField<KrylovReal, 2 * N> nodal_rates;

        template <class Visit>
        SRE_HD void forEachArray(Visit &&visit)
        {
            visitFields(visit, stages + 1, local_forcing, gradient_offsets, state_offsets, gradients, states);
            visitFields(visit, upper_items, offset_levels, sweep_levels);
            visitFields(visit, stages, nodal_rates);
        }
    };
} // namespace sre
