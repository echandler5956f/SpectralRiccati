#pragma once

#include "sre/banded/superblock_terms.cuh"
#include "sre/lattice/lattice_storage.hpp"
#include "sre/lattice/view_stencil.cuh"
#include "sre/linalg/double_float.hpp"
#include "sre/linalg/packed_hamiltonian.hpp"
#include "sre/team/team_fields.cuh"
#include "sre/team/team_hamiltonian.cuh"
#include "sre/team/team_triple.cuh"

namespace sre
{
    // Accumulating Rho local modes of (46) for kModeEntries packed Hamiltonian entries at a time bounds register
    // pressure at large N while keeping stencil loads in flight.
    inline constexpr int kModeEntries = 4;

    template <class Real, int N, int Rho, int Nodes, class KrylovReal, int W>
    SRE_HD void teamLocalModes(const Team<W> &team, const KrylovReal *nodal, long stages,
                               const Real (&weights)[Rho][Nodes], LocalModes<Real, N, Rho, W> modes)
    {
        constexpr int PackedSize = PackedHamiltonianSize<N>;
        for (int first = team.lane; first < PackedSize; first += kModeEntries * W)
        {
            Real packed[Rho][kModeEntries] = {};
#pragma unroll
            for (int i = 0; i < Nodes; ++i)
#pragma unroll
                for (int l = 0; l < kModeEntries; ++l)
                {
                    const int e = first + l * W < PackedSize ? first + l * W : 0;
                    const Real value = Real(nodal[e * stages + i]);
                    for (int k = 0; k < Rho; ++k) packed[k][l] = multiplyAdd(weights[k][i], value, packed[k][l]);
                }
#pragma unroll
            for (int l = 0; l < kModeEntries; ++l)
                for (int k = 0; k < Rho && first + l * W < PackedSize; ++k)
                    expandHamiltonianEntry(packed[k][l], first + l * W, modes[k]);
        }
        team.sync();
    }

    template <class Real, int N, int Rho, class KrylovReal = double>
    struct ViewFields
    {
        using Field = FieldReal<Real>;
        LatticeShape shape;
        const double *view_widths, *horizons;
        const KrylovReal *nodal_hamiltonians;
        const int *stencil_first;
        const double *stencil_weights;
        StateViewField<N, Field, TripleSize<N>> triples;
        StateViewField<N, Field, ForcingMapSize<N, Rho>> forcing_maps;

        SRE_HD Real tau(int b, int j) const { return Real(horizons[b] * view_widths[j]); }

        template <int W>
        SRE_HD void localModes(const Team<W> &team, int b, int j, LocalModes<Real, N, Rho, W> modes) const
        {
            constexpr int Nodes = StencilWidth<Rho>;
            Real weights[Rho][Nodes];
            for (int k = 0; k < Rho; ++k)
                for (int i = 0; i < Nodes; ++i)
                    weights[k][i] = Real(stencil_weights[(k * Nodes + i) * long(shape.views) + j]);
            teamLocalModes(team,
                           nodal_hamiltonians + long(b) * PackedHamiltonianSize<N> * shape.stages + stencil_first[j],
                           shape.stages, weights, modes);
        }

        // Multiplying H_breve_j by tau_j converts the condensed view Hamiltonian into the transition triple (47) stored
        // alongside the local forcing maps.
        template <class Maps, int W>
        SRE_HD void store(const Team<W> &team, int b, int j, HamiltonianView<N, Real, W> effective, Maps maps) const
        {
            const Real tau = this->tau(b, j);
            teamForEntries(team, [tau](auto &x) { x *= tau; }, effective.blocks);
            teamStoreTriple(team,
                            TripleTiles<Real, N, W>{effective.drift(), effective.authority(), effective.curvature()},
                            triples.template at<W>(b, shape.views, j));
            teamStore(team, transpose(maps), forcing_maps.template at<W>(b, shape.views, j));
        }
    };
} // namespace sre
