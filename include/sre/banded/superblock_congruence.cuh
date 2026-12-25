#pragma once

#include "sre/banded/superblock_geometry.hpp"
#include "sre/team/team_hamiltonian.cuh"

namespace sre
{
    // Cross-coupling C = e_L c from the superblock above acts only on top slot L. By the Woodbury identity,
    // Y = (I + C)^{-1} = I - e_L V with V = (I + c e_L)^{-1} c, so one 2N x 2N inverse transforms the entire
    // superblock. Under the symplectic adjoint X^* = J^T X^T J, H maps to Y^* H Y. Because S = J H is symmetric, this
    // congruence reduces to Y^T S Y = S - Z V - V^T Z^T with Z = S e_L - V^T (e_L^T S e_L) / 2. A superblock of P = N
    // states has e_L = I, so the inverse is Y itself.
    template <class Real, int P, int N, int W>
    struct CongruenceWork
    {
        static constexpr int Pair = 2 * N;
        TeamMatrix<Real, Pair, Pair, W> inverse, corner;
        TeamMatrix<Real, Pair, 2 * P, W> map;
        TeamMatrix<Real, 2 * P, Pair, W> update;

        SRE_HD explicit CongruenceWork(TeamArena<W> &arena) : inverse(arena), corner(arena), map(arena), update(arena)
        {
        }
    };

    template <int P, class Cross, class Real, int Pair, int Stride, bool Padded, int W>
    SRE_HD void congruenceInverse(const Team<W> &team, Cross cross, int last,
                                  Tile<Real, Pair, Pair, Stride, false, Padded> inverse)
    {
        constexpr int N = Pair / 2;
        for (int half = 0; half < 2; ++half)
            teamCopyInPass(team, inverse.template block<Pair, N>(0, half * N),
                           cross.template block<Pair, N>(0, half * P + last));
        team.sync();
        teamShiftDiagonalInPass(team, inverse, Real(1));
        team.sync();
        teamInverse(team, inverse);
    }

    // For S = J H = [-Q, -A^T; -A, N], slot L contributes the four scaled sub-blocks below.
    template <int N, int Rows, class Real, int P, class Out, int W>
    SRE_HD_PART void symmetricColumnsInPass(const Team<W> &team, HamiltonianView<P, const Real, W> H, int row, int last,
                                            Real scale, Out out)
    {
        const auto states = out.template rows<Rows>(0), costates = out.template rows<Rows>(Rows);
        teamCopyScaledInPass(team, states.template block<Rows, N>(0, 0), -scale,
                             H.curvature().template block<Rows, N>(row, last));
        teamCopyScaledInPass(team, states.template block<Rows, N>(0, N), -scale,
                             transpose(H.drift().template block<N, Rows>(last, row)));
        teamCopyScaledInPass(team, costates.template block<Rows, N>(0, 0), -scale,
                             H.drift().template block<Rows, N>(row, last));
        teamCopyScaledInPass(team, costates.template block<Rows, N>(0, N), scale,
                             H.authority().template block<Rows, N>(row, last));
    }

    template <int N, class Cross, class Real, int P, int Capacity, int W>
    SRE_HD void applyCongruence(const Team<W> &team, Cross cross, int last, CongruenceWork<Real, Capacity, N, W> &work,
                                HamiltonianView<P, Real, W> H)
    {
        constexpr int Pair = 2 * N, Size = 2 * P;
        const TeamTile<Real, Pair, Pair, W> inverse = work.inverse.tile(), corner = work.corner.tile();
        const HamiltonianView<P, const Real, W> data = H;
        symmetricColumnsInPass<N, N>(team, data, last, last, Real(P == N ? 1 : 0.5), corner);
        if constexpr (P == N)
        {
            team.sync();
            const TeamTile<Real, Pair, Pair, W> SY{work.update.array.data()};
            const auto Y1 = inverse.template block<Pair, N>(0, 0), Y2 = inverse.template block<Pair, N>(0, N);
            const auto SY1 = SY.template block<Pair, N>(0, 0), SY2 = SY.template block<Pair, N>(0, N);
            teamAssign(team, SY, corner * inverse);
            teamAssignInPass(team, H.drift(), -(transpose(Y2) * SY1));
            teamAssignInPass(team, symmetric(H.authority()), transpose(Y2) * SY2);
            teamAssignInPass(team, symmetric(H.curvature()), -(transpose(Y1) * SY1));
        }
        else
        {
            static_assert(P == Capacity, "the congruence arrays hold the superblock");
            const TeamTile<Real, Pair, Size, W> V = work.map.tile();
            const TeamTile<Real, Size, Pair, W> Z = work.update.tile();
            teamAssignInPass(team, V, inverse * cross.template block<Pair, Size>(0, 0));
            symmetricColumnsInPass<N, P>(team, data, 0, last, Real(1), Z);
            team.sync();
            teamSubtract(team, Z, transpose(V) * corner);
            const auto Z1 = Z.template rows<P>(0), Z2 = Z.template rows<P>(P);
            const auto V1 = V.template block<Pair, P>(0, 0), V2 = V.template block<Pair, P>(0, P);
            teamAddInPass(team, H.drift(), Z2 * V1 + transpose(V2) * transpose(Z1));
            teamSubtractInPass(team, symmetric(H.authority()), Z2 * V2 + transpose(V2) * transpose(Z2));
            teamAddInPass(team, symmetric(H.curvature()), Z1 * V1 + transpose(V1) * transpose(Z1));
        }
        team.sync();
        teamSymmetrizePair(team, H.authority(), H.curvature());
    }

    // Applying Y^* in place stages J^T e_L^T x in the leading 2N rows of folded_rows before updating x.
    template <int P, class Real, int N, int Capacity, int Lanes, class Folded, class X, int W>
    SRE_HD void applyAdjoint(const Team<W> &team, CongruenceWork<Real, Capacity, N, Lanes> &work, int last,
                             Folded folded_rows, X x)
    {
        constexpr int Pair = 2 * N;
        const auto folded = folded_rows.template rows<Pair>(0);
        const auto x1 = x.template rows<P>(0), x2 = x.template rows<P>(P);
        teamCopyInPass(team, folded.template rows<N>(0), x2.template rows<N>(last));
        teamCopyScaledInPass(team, folded.template rows<N>(N), Real(-1), x1.template rows<N>(last));
        team.sync();
        if constexpr (P == N)
        {
            const auto Y = work.inverse.tile();
            teamAssign(team, x1, -(transpose(Y.template block<Pair, N>(0, N)) * folded));
            teamAssign(team, x2, transpose(Y.template block<Pair, N>(0, 0)) * folded);
        }
        else
        {
            const auto V = work.map.tile();
            teamAdd(team, x1, transpose(V.template block<Pair, P>(0, P)) * folded);
            teamSubtract(team, x2, transpose(V.template block<Pair, P>(0, 0)) * folded);
        }
    }
} // namespace sre
