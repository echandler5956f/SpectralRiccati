#pragma once

#include "sre/team/tile_entries.cuh"
#include "sre/team/tile_products.cuh"

namespace sre
{
    // Eliminating the superblock above introduces the cross-coupling U_k of Section VI-C on top slot L of the
    // superblock below. Conjugating Section VI-C's congruence by J maps U_k to I + e_L d with d = J^T c J. Because
    // I + e_L d differs from the identity on only those 2N rows, the Woodbury identity reduces its inverse across the
    // entire superblock to a single 2N x 2N inversion of I + d e_L.
    template <class Real, int N, int Capacity, int W>
    class CrossElimination
    {
    public:
        static constexpr int Pair = 2 * N;
        using Square = TeamTile<Real, 2 * Capacity, 2 * Capacity, W>;
        using Block = TeamTile<Real, Pair, Pair, W>;
        static constexpr int WorkEntries =
            4 * N * rowStride<Real, N, W>() + (Capacity > N ? Pair * rowStride<Real, Pair, W>() : 0);
        static constexpr int RowEntries = rowStride<Real, 2 * Capacity, W>();
        static constexpr int WorkRows = (WorkEntries + RowEntries - 1) / RowEntries;

        SRE_HD explicit CrossElimination(TeamArena<W> &arena) : map_(arena), inverse_(arena) {}

        // Slot zero of the upper superblock's rate map supplies d = scale * J^T (rates)_0 for the 2N x 2N pivot
        // I + d e_L.
        template <class Rates>
        SRE_HD void factor(const Team<W> &team, Real scale, Rates rates, Square coupling, Square work)
        {
            constexpr int States = Rates::Cols / 2;
            const TeamTile<Real, Pair, Rates::Cols, W> d{coupling.entries};
            teamCopyScaledInPass(team, d.template rows<N>(0), -scale, rates.template rows<N>(Rates::Rows / 2));
            teamCopyScaledInPass(team, d.template rows<N>(N), scale, rates.template rows<N>(0));
            team.sync();
            if constexpr (States == N)
            {
                teamShiftDiagonal(team, d, Real(1));
                invert(team, inverse_.tile(), d, work);
            }
            else
            {
                const Block pivot{work.entries};
                const Square blocks{work.entries + Pair * rowStride<Real, Pair, W>()};
                for (int half = 0; half < 2; ++half)
                    teamCopyInPass(team, pivot.template block<Pair, N>(0, half * N),
                                   d.template block<Pair, N>(0, half * States + States - N));
                team.sync();
                teamShiftDiagonal(team, pivot, Real(1));
                invert(team, inverse_.tile(), pivot, blocks);
                teamAssign(team, map_.tile(), inverse_.tile() * d);
            }
        }

        template <class Columns>
        SRE_HD void solveAdjoint(const Team<W> &team, Real scale, Columns x, Columns out)
        {
            constexpr int States = Columns::Rows / 2;
            if constexpr (States == N) teamAssign(team, out, scale * (transpose(inverse_.tile()) * x));
            else
            {
                const auto map = map_.tile();
                teamCopy(team, out, x);
                teamSubtract(team, out,
                             transpose(map.template rows<N>(0)) * x.template rows<N>(States - N) +
                                 transpose(map.template rows<N>(N)) * x.template rows<N>(2 * States - N));
                if (scale != Real(1)) teamForEntries(team, [scale](auto &e) { e *= scale; }, out);
            }
        }
        // RiccatiKalmanStep never reads the lower-left (-A^T) quadrant of -H J, so single-mode superblocks skip
        // computing it.
        template <class Matrix>
        SRE_HD void solveAdjointRight(const Team<W> &team, Matrix x, Matrix out)
        {
            constexpr int Size = Matrix::Rows, States = Size / 2;
            if constexpr (States == N)
            {
                teamAssign(team, out.template rows<N>(0), x.template rows<N>(0) * inverse_.tile());
                teamAssign(team, out.quadrant(1, 1),
                           x.template rows<N>(N) * inverse_.tile().template block<Pair, N>(0, N));
            }
            else
            {
                const auto map = map_.tile();
                teamCopy(team, out, x);
                teamSubtract(team, out,
                             x.template block<Size, N>(0, States - N) * map.template rows<N>(0) +
                                 x.template block<Size, N>(0, 2 * States - N) * map.template rows<N>(N));
            }
        }
        template <class Matrix>
        SRE_HD Matrix inverseAdjointTransposed(const Team<W> &team, Matrix storage)
        {
            constexpr int Size = Matrix::Rows, States = Size / 2;
            if constexpr (States == N) return {inverse_.array.data()};
            else
            {
                const auto map = map_.tile();
                teamIdentity(team, storage);
                teamAddScaledInPass(team, storage.template rows<N>(States - N), Real(-1), map.template rows<N>(0));
                teamAddScaledInPass(team, storage.template rows<N>(2 * States - N), Real(-1), map.template rows<N>(N));
                team.sync();
                return storage;
            }
        }

    private:
        // On short views I + d e_L stays near the identity, allowing 2x2 block inversion with N x N partial pivoting.
        SRE_HD static void invert(const Team<W> &team, Block out, Block a, Square work)
        {
            constexpr int Entries = N * rowStride<Real, N, W>();
            const TeamTile<Real, N, N, W> X{work.entries}, Y{X.entries + Entries}, L{Y.entries + Entries},
                V{L.entries + Entries};
            teamInverse(team, X, a.quadrant(0, 0));
            teamAssign(team, L, a.quadrant(1, 0) * X);
            teamAssign(team, V, X * a.quadrant(0, 1));
            teamAssign(team, out.quadrant(1, 1), a.quadrant(1, 1) - L * a.quadrant(0, 1));
            teamInverse(team, Y, out.quadrant(1, 1));
            teamCopy(team, out.quadrant(1, 1), Y);
            teamAssign(team, out.quadrant(1, 0), -(Y * L));
            teamAssign(team, out.quadrant(0, 1), -(V * Y));
            teamAssign(team, out.quadrant(0, 0), X - V * out.quadrant(1, 0));
        }

        TeamMatrix<Real, Pair, (Capacity > N ? 2 * Capacity : 1), W> map_;
        TeamMatrix<Real, Pair, Pair, W> inverse_;
    };
} // namespace sre
