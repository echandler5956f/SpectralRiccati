#pragma once

#include "sre/lattice/lattice_storage.hpp"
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
        StateViewField<N, const Real, Maps> forcing_maps;
        StateViewField<N, const Real, TriangleSize<N>> value_hessians;
        StateViewField<N, const Real, N * N> transitions, resolvents;
        StateViewField<N, Real, N> gradient_offsets, state_offsets;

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
                       transpose(fieldMatrix<Modes, Pair>(forcing_maps.template at<W>(b, views, j))) * forcing);
            teamForEntriesInPass(team, [tau](auto &x) { x *= tau; }, state);
            teamForEntriesInPass(team, [tau](auto &x) { x *= -tau; }, gradient);
            team.sync();
            teamAssign(team, hessian_displacement,
                       fieldMatrix<N, N>(value_hessians.template at<W>(b, views, j)) * state);
            teamAssignInPass(team, state_offset,
                             transpose(fieldMatrix<N, N>(resolvents.template at<W>(b, views, j))) * state);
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
        StateViewField<N, const Real, TriangleSize<N>> authorities;
        StateViewField<N, const Real, N> gradients;
        StateViewField<N, Real, N> state_offsets;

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
    struct NodalPairs
    {
        LatticeShape shape;
        StateViewField<N, const Real, N> states, gradients;
        StateViewField<N, const Real, TriangleSize<N>> value_hessians;
        ItemField<KrylovReal, 2 * N> pairs;

        template <int W>
        struct Work
        {
            TeamMatrix<Real, N, 1, W> state, costate;
            SRE_HD explicit Work(TeamArena<W> &arena) : state(arena), costate(arena) {}
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int i, Work<W> &work) const
        {
            const int views = shape.views;
            const TeamTile<Real, N, 1, W> state = work.state.tile(), costate = work.costate.tile();
            teamLoad(team, states.template at<W>(b, views, i + 1), state);
            teamLoad(team, gradients.template at<W>(b, views, i), costate);
            teamAdd(team, costate, fieldMatrix<N, N>(value_hessians.template at<W>(b, views, i)) * state);
            const auto pair = pairs.at(b, shape.stages, i);
            teamStore(team, state, pair.template part<N>(0));
            teamStore(team, costate, pair.template part<N>(N));
        }
    };
} // namespace sre
