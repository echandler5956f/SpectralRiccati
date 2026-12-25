#pragma once

#include "sre/lattice/lattice_storage.hpp"
#include "sre/linalg/packed_hamiltonian.hpp"
#include "sre/team/field_products.cuh"
#include "sre/team/team_fields.cuh"
#include "sre/team/tile_entries.cuh"

namespace sre
{
    // ViewForcing contracts each view's forcing maps with the local residual modes in Algorithm 2.
    // Closing the resulting open-loop displacements in (47) against P_j yields the backward and forward scan offsets.
    template <class Real, int Rho, int N, class KrylovReal = double>
    struct ViewForcing
    {
        static constexpr int Pair = 2 * N, Modes = Pair * Rho, Maps = ForcingMapSize<N, Rho>;
        LatticeShape shape;
        const double *widths, *horizons;
        ItemField<const KrylovReal, Modes> local_forcing;
        ViewField<const Real, Maps> forcing_maps;
        ViewField<const Real, TriangleSize<N>> value_hessians;
        ViewField<const Real, N * N> transitions, resolvents;
        ViewField<Real, N> gradient_offsets, state_offsets;

        template <int W>
        struct Work
        {
            TeamMatrix<Real, Modes, 1, W> forcing;
            TeamMatrix<Real, Pair, 1, W> displacements;
            TeamMatrix<Real, N, 1, W> hessian_displacement, state_offset;
            SRE_HD explicit Work(TeamArena<W> &arena)
                : forcing(arena), displacements(arena), hessian_displacement(arena), state_offset(arena)
            {
            }
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int j, Work<W> &work) const
        {
            const int views = shape.views;
            const Real tau = Real(horizons[b] * widths[j]);
            const TeamTile<Real, Modes, 1, W> forcing = work.forcing.tile();
            const TeamTile<Real, Pair, 1, W> displacements = work.displacements.tile();
            const TeamTile<Real, N, 1, W> state = displacements.template rows<N>(0),
                                          gradient = displacements.template rows<N>(N),
                                          hessian_displacement = work.hessian_displacement.tile(),
                                          state_offset = work.state_offset.tile();
            const auto local = local_forcing.at(b, views, j);
            team.template forEachStaged<Modes>([&](int c) { return local[c % Pair * Rho + c / Pair]; },
                                               [&](int c, KrylovReal value) { forcing[c] = Real(value); });
            team.sync();
            teamAssign(team, displacements,
                       fieldMatrix<Pair, Modes>(forcing_maps.template at<W>(b, views, j)) * forcing);
            teamForEntriesInPass(team, [tau](auto &x) { x *= tau; }, state);
            teamForEntriesInPass(team, [tau](auto &x) { x *= -tau; }, gradient);
            team.sync();
            teamAssign(team, hessian_displacement,
                       fieldMatrix<N, N>(value_hessians.template at<W>(b, views, j)) * state);
            teamAssignInPass(team, state_offset, fieldMatrix<N, N>(resolvents.template at<W>(b, views, j)) * state);
            teamForEntries(team, [](auto &y, const auto &x) { y += x; }, gradient, hessian_displacement);
            teamAdd(team, gradient,
                    transpose(fieldMatrix<N, N>(transitions.template at<W>(b, views, j))) * hessian_displacement);
            teamStore(team, gradient, gradient_offsets.template at<W>(b, views, j));
            teamStore(team, state_offset, state_offsets.template at<W>(b, views, j));
        }
    };

    template <class Real, int N>
    struct StateOffsets
    {
        LatticeShape shape;
        ViewField<const Real, TriangleSize<N>> authorities;
        ViewField<const Real, N> gradients;
        ViewField<Real, N> state_offsets;

        template <int W>
        struct Work
        {
            TeamMatrix<Real, N, 1, W> gradient, state_offset;
            SRE_HD explicit Work(TeamArena<W> &arena) : gradient(arena), state_offset(arena) {}
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int j, Work<W> &work) const
        {
            const int views = shape.views;
            const TeamTile<Real, N, 1, W> gradient = work.gradient.tile(), state_offset = work.state_offset.tile();
            teamLoad(team, gradients.template at<W>(b, views, j), gradient);
            teamLoad(team, state_offsets.template at<W>(b, views, j), state_offset);
            teamSubtract(team, state_offset, fieldMatrix<N, N>(authorities.template at<W>(b, views, j)) * gradient);
            teamStore(team, state_offset, state_offsets.template at<W>(b, views, j));
        }
    };

    // Node i pairs P_i and p_i from view i's right endpoint with x_i from view i + 1's left endpoint.
    template <class Real, int N, class KrylovReal = double>
    struct NodalRates
    {
        static constexpr int Pair = 2 * N;
        LatticeShape shape;
        ItemField<const KrylovReal, PackedHamiltonianSize<N>> nodal_hamiltonians;
        ViewField<const Real, N> states, gradients;
        ViewField<const Real, TriangleSize<N>> value_hessians;
        ItemField<KrylovReal, Pair> rates;

        template <int W>
        struct Work
        {
            TeamMatrix<Real, Pair, 1, W> z;
            SRE_HD explicit Work(TeamArena<W> &arena) : z(arena) {}
        };

        template <class Vector, int W>
        SRE_HD void nodalPair(const Team<W> &team, int b, int i, Vector state, Vector costate) const
        {
            const int views = shape.views;
            teamLoad(team, states.template at<W>(b, views, i + 1), state);
            teamLoad(team, gradients.template at<W>(b, views, i), costate);
            teamAdd(team, costate, fieldMatrix<N, N>(value_hessians.template at<W>(b, views, i)) * state);
        }

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int i, Work<W> &work) const
        {
            const TeamTile<Real, Pair, 1, W> z = work.z.tile();
            nodalPair(team, b, i, z.template rows<N>(0), z.template rows<N>(N));
            const int stages = shape.stages;
            const auto hamiltonian = nodal_hamiltonians.at(b, stages, i);
            auto packed = [&](int offset, int r, int c) { return Real(hamiltonian[offset + packedIndex<N>(r, c)]); };
            const auto rate = rates.at(b, stages, i);
            team.template forEach<Pair>(
                [&](int r)
                {
                    Real sum = 0;
#pragma unroll
                    for (int c = 0; c < N; ++c)
                        sum += r < N ? Real(hamiltonian[r * N + c]) * z[c] - packed(N * N, r, c) * z[N + c]
                                     : -packed(N * N + TriangleSize<N>, r - N, c) * z[c] -
                                           Real(hamiltonian[c * N + r - N]) * z[N + c];
                    rate[r] = KrylovReal(sum);
                });
            team.sync();
        }
    };
} // namespace sre
