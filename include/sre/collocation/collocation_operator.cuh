#pragma once

#include "sre/collocation/collocation_kernels.cuh"
#include "sre/legendre/dense_product_tables.hpp"
#include "sre/mapping/mapping.hpp"
#include "sre/runtime/batch_arrays.hpp"
#include "sre/runtime/field_runs.cuh"

namespace sre
{
    template <int N, class K = double>
    struct CollocationScratch
    {
        int stages;
        K *first, *second;

        template <class Visit>
        SRE_HD void forEachArray(Visit &&visit)
        {
            visit(first, 2L * N * stages);
            visit(second, 2L * N * stages);
        }
    };

    // CollocationOperator evaluates the global Hamiltonian collocation system C v = r in (51) over modal rate pairs,
    // with homogeneous boundary data in C and boundary anchor z_b = (x_0, Q_f x_0 + q_f) folded into r.
    template <int N, class K = double>
    struct CollocationOperator
    {
        static constexpr int Pair = 2 * N;
        int stages;
        const K *nodal_hamiltonians;
        const double *horizons, *terminal_hessians;
        CollocationScratch<N, K> scratch;

        SRE_HD CollocationOperator from(long b) const
        {
            return {stages, nodal_hamiltonians + b * PackedHamiltonianSize<N> * stages, horizons + b,
                    terminal_hessians + b * TriangleSize<N>, fromProblem(scratch, b)};
        }

        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void apply(Map &map, const K *rates, K *out) const
        {
            K *nodal_states = scratch.second, *nodal_rates = scratch.first, *rate_modes = scratch.second;
            trajectory(map, rates, nullptr, nodal_states);
            map.threads(entries(),
                        NodalProduct<N, K>{stages, nodal_hamiltonians, nodal_states, nullptr, nullptr, nodal_rates});
            map.transform(Product::Analysis, nodal_rates, rate_modes, Pair);
            map.threads(fieldRuns<K>(entries()), Difference<K>{entries(), rates, rate_modes, out});
        }

        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void rightHandSide(Map &map, const double *forcing, const double *anchors, K *out) const
        {
            K *nodal_rates = scratch.second;
            map.threads(entries(),
                        NodalProduct<N, K>{stages, nodal_hamiltonians, nullptr, anchors, forcing, nodal_rates});
            map.transform(Product::Analysis, nodal_rates, out, Pair);
        }

        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void trajectory(Map &map, const K *rates, const double *anchors, K *nodal_states) const
        {
            K *state_modes = scratch.first;
            map.threads(entries(),
                        IntegrateModes<N, K>{stages, horizons, terminal_hessians, anchors, rates, state_modes});
            map.transform(Product::Synthesis, state_modes, nodal_states, Pair);
        }

        SRE_HD long entries() const { return long(Pair) * stages; }
    };
} // namespace sre
