#pragma once

#include "sre/banded/banded_view_chain.cuh"
#include "sre/banded/depth_bound.hpp"
#include "sre/lattice/view_fields.cuh"
#include "sre/linalg/double_float_math.hpp"
#include "sre/runtime/shared_count.hpp"
#include "sre/team/team_inertia.cuh"
#include "sre/team/team_triple.cuh"

namespace sre
{
    template <class Real, class Step, int N, int Rho, int Depth, int Padding, class KrylovReal = double>
    struct CondenseViews
    {
        static constexpr bool PerView = true;
        using Chain = BandedViewChain<Step, N, Rho, Depth, Padding>;
        using Fields = ViewFields<Real, N, Rho, KrylovReal>;
        using Coefficients = ChainCoefficients<Real, Rho, Depth>;
        Fields fields;
        const Real *coefficient_tables;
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
            Chain::condense(team, Coefficients{coefficient_tables + long(c) * Coefficients::Size}, local,
                            fields.tau(b, j), DepthCandidates<Rho, Depth>::top(c), work.chain, effective,
                            work.maps.tile());
            fields.store(team, b, j, effective, work.maps.tile());
        }
    };

    // Each view with non-finite entries contributes kNonFiniteMorse, which lies far below any sum of valid counts.
    inline constexpr long long kNonFiniteMorse = -(1LL << 32);

    SRE_HD bool nonFiniteMorse(long long index) { return index < kNonFiniteMorse / 2; }

    // Closing each view's open-loop map in (47) against P_j yields the temporal resolvent D_j and transition F_hat_j.
    // By Haynsworth inertia additivity, view j contributes n_-([P_j, -I; -I, -tau_j N_breve_j]) - N to the Morse index
    // of the reduced Hessian, plus one when det F_j < 0 signals an odd interior focal-point count.
    // Equilibrating the traces of P_j and tau_j N_breve_j balances their reciprocal units before symmetric pivoting.
    template <class Real, int N>
    struct ViewTransitions
    {
        static constexpr bool PerView = true;
        using Field = FieldReal<Real>;
        static constexpr int Pair = 2 * N;
        LatticeShape shape;
        ViewField<const Field, TripleSize<N>> triples;
        ViewField<const Field, TriangleSize<N>> value_hessians;
        ViewField<Field, N * N> resolvents, transitions;
        ViewField<Field, TriangleSize<N>> authorities;
        long long *morse_indices;

        template <int W>
        struct Work
        {
            TripleArrays<Real, N, W> triple;
            TeamMatrix<Real, N, N, W> hessian, resolvent, product, scratch;
            TeamMatrix<Real, Pair, Pair, W> junction;
            SRE_HD explicit Work(TeamArena<W> &arena)
                : triple(arena), hessian(arena), resolvent(arena), product(arena), scratch(arena), junction(arena)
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
            const long long contribution = morseContribution(team, triple, hessian, work.junction.tile(), product);
            if (team.lane == 0) addShared(morse_indices + b, contribution);
            teamClosedLoop(team, triple.transition_increment, triple.covariance, hessian, resolvent, product,
                           work.scratch.tile());
            teamStore(team, resolvent, resolvents.template at<W>(b, views, j));
            teamStore(team, product, transitions.template at<W>(b, views, j));
            teamAssign(team, product, resolvent * triple.covariance);
            teamStore(team, product, authorities.template at<W>(b, views, j));
        }

    private:
        template <int W>
        SRE_HD static long long
        morseContribution(const Team<W> &team, TripleTiles<Real, N, W> triple, TeamTile<Real, N, N, W> hessian,
                          TeamTile<Real, Pair, Pair, W> junction, TeamTile<Real, N, N, W> transition)
        {
            Real hessian_size = Real(0), covariance_size = Real(0);
            for (int i = 0; i < N; ++i)
            {
                hessian_size += magnitude(hessian(i, i));
                covariance_size += magnitude(triple.covariance(i, i));
            }
            if (!isfinite(double(hessian_size + covariance_size))) return kNonFiniteMorse;
            const Real balance =
                hessian_size > Real(0) && covariance_size > Real(0) ? sqrt(covariance_size / hessian_size) : Real(1);
            teamCopyScaledInPass(team, junction.quadrant(0, 0), balance, hessian);
            teamCopyScaledInPass(team, junction.quadrant(1, 1), -reciprocal(balance), triple.covariance);
            teamZeroInPass(team, junction.quadrant(0, 1));
            teamZeroInPass(team, junction.quadrant(1, 0));
            teamCopyInPass(team, transition, triple.transition_increment);
            team.sync();
            teamShiftDiagonalInPass(team, junction.quadrant(0, 1), Real(-1));
            teamShiftDiagonalInPass(team, junction.quadrant(1, 0), Real(-1));
            teamShiftDiagonalInPass(team, transition, Real(1));
            team.sync();
            const int junction_count = teamNegativeEigenvalues(team, junction) - N;
            return junction_count + (teamDeterminantSign(team, transition) < 0);
        }
    };
} // namespace sre
