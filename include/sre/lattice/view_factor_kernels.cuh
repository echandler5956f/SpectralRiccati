#pragma once

#include "sre/banded/banded_view_chain.cuh"
#include "sre/banded/depth_bound.hpp"
#include "sre/lattice/view_fields.cuh"
#include "sre/team/team_triple.cuh"

namespace sre
{
    template <class Real, class Step, int N, int Rho, int Depth, int Padding, class KrylovReal = double>
    struct CondenseViews
    {
        static constexpr bool PerView = true;
        using Chain = BandedViewChain<Step, N, Rho, Depth, Padding>;
        using Fields = ViewFields<Real, N, Rho, KrylovReal>;
        using Operators = LegendreOperators<Real, Rho, Depth>;
        Fields fields;
        const Real *operator_tables;
        const int *candidates;

        template <int W>
        struct Work
        {
            TeamMatrix<Real, Rho * 3 * N, N, W> modes;
            TeamMatrix<Real, 3 * N, N, W> effective;
            TeamMatrix<Real, 2 * N, 2 * N * Rho, W> maps;
            typename Chain::template Work<Real, W> chain;
            SRE_HD explicit Work(TeamArena<W> &arena) : modes(arena), effective(arena), maps(arena), chain(arena) {}
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int j, Work<W> &work) const
        {
            const int c = candidates[long(b) * fields.shape.views + j];
            const LocalModes<Real, N, Rho, W> modes{work.modes.tile()};
            const LocalModes<const Real, N, Rho, W> local = modes;
            const HamiltonianView<N, Real, W> effective{work.effective.tile()};
            fields.localModes(team, b, j, modes);
            Chain::condense(team, Operators{operator_tables + long(c) * Operators::Size}, local, fields.tau(b, j),
                            FixedCandidateDepths<Rho, Depth>::top(c), work.chain, effective, work.maps.tile());
            fields.store(team, b, j, effective, work.maps.tile());
        }
    };

    // Closing each view's open-loop map in (47) against P_j yields the temporal resolvent D_j and transition F_hat_j.
    template <class Real, int N>
    struct ViewTransitions
    {
        static constexpr bool PerView = true;
        using Field = FieldReal<Real>;
        LatticeShape shape;
        StateViewField<N, const Field, TripleSize<N>> triples;
        StateViewField<N, const Field, TriangleSize<N>> value_hessians;
        StateViewField<N, Field, N * N> resolvents, transitions;
        StateViewField<N, Field, TriangleSize<N>> authorities;

        template <int W>
        struct Work
        {
            TripleArrays<Real, N, W> triple;
            TeamMatrix<Real, N, N, W> hessian, resolvent, product, scratch;
            SRE_HD explicit Work(TeamArena<W> &arena)
                : triple(arena), hessian(arena), resolvent(arena), product(arena), scratch(arena)
            {
            }
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int j, Work<W> &work) const
        {
            const int views = shape.views;
            const TripleTiles<Real, N, W> triple = work.triple.tiles();
            const TeamTile<Real, N, N, W> hessian = work.hessian.tile(), resolvent = work.resolvent.tile(),
                                          product = work.product.tile();
            teamLoadTriple(team, triples.template at<W>(b, views, j), triple);
            teamLoad(team, value_hessians.template at<W>(b, views, j), hessian);
            teamClosedLoop(team, triple.transition_increment, triple.covariance, hessian, resolvent, product,
                           work.scratch.tile());
            teamStore(team, transpose(resolventIn<W>(resolvent)), resolvents.template at<W>(b, views, j));
            teamStore(team, product, transitions.template at<W>(b, views, j));
            teamAssign(team, product, resolventIn<W>(resolvent) * triple.covariance);
            teamStore(team, product, authorities.template at<W>(b, views, j));
        }
    };
} // namespace sre
