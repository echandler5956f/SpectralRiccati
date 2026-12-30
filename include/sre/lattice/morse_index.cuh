#pragma once

#include "sre/lattice/lattice_storage.hpp"
#include "sre/linalg/double_float_math.hpp"
#include "sre/runtime/shared_count.hpp"
#include "sre/team/team_fields.cuh"
#include "sre/team/team_inertia.cuh"
#include "sre/team/team_triple.cuh"

namespace sre
{
    // Each view with non-finite entries contributes kNonFiniteMorse, which lies far below any sum of valid counts.
    inline constexpr long long kNonFiniteMorse = -(1LL << 32);

    SRE_HD bool nonFiniteMorse(long long index) { return index < kNonFiniteMorse / 2; }

    // By Haynsworth inertia additivity, view j contributes n_-([P_j, -I; -I, -tau_j N_breve_j]) - N to the Morse index
    // of the reduced Hessian, plus one when det F_j < 0 signals an odd interior focal-point count.
    // Equilibrating the traces of P_j and tau_j N_breve_j balances their reciprocal units before symmetric pivoting.
    template <class Real, int N>
    struct MorseContributions
    {
        static constexpr bool PerView = true;
        using Field = FieldReal<Real>;
        static constexpr int Pair = 2 * N;
        LatticeShape shape;
        StateViewField<N, const Field, TripleSize<N>> triples;
        StateViewField<N, const Field, TriangleSize<N>> value_hessians;
        long long *morse_indices;

        template <int W>
        struct Work
        {
            TripleArrays<Real, N, W> triple;
            TeamMatrix<Real, N, N, W> hessian;
            TeamMatrix<Real, Pair, Pair, W> junction;
            SRE_HD explicit Work(TeamArena<W> &arena) : triple(arena), hessian(arena), junction(arena) {}
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int j, Work<W> &work) const
        {
            const TripleTiles<Real, N, W> triple = work.triple.tiles();
            const TeamTile<Real, N, N, W> hessian = work.hessian.tile();
            teamLoadTriple(team, triples.template at<W>(b, shape.views, j), triple);
            teamLoad(team, value_hessians.template at<W>(b, shape.views, j), hessian);
            const long long count = contribution(team, triple, hessian, work.junction.tile());
            if (team.lane == 0) addShared(morse_indices + b, count);
        }

    private:
        template <int W>
        SRE_HD static long long contribution(const Team<W> &team, TripleTiles<Real, N, W> triple,
                                             TeamTile<Real, N, N, W> hessian, TeamTile<Real, Pair, Pair, W> junction)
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
            team.sync();
            teamShiftDiagonalInPass(team, junction.quadrant(0, 1), Real(-1));
            teamShiftDiagonalInPass(team, junction.quadrant(1, 0), Real(-1));
            teamShiftDiagonalInPass(team, triple.transition_increment, Real(1));
            team.sync();
            const int junction_count = teamNegativeEigenvalues(team, junction) - N;
            return junction_count + (teamDeterminantSign(team, triple.transition_increment) < 0);
        }
    };
} // namespace sre
