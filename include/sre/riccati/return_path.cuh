#pragma once

#include "sre/team/block_staging.cuh"
#include "sre/team/tile_entries.cuh"

#include <type_traits>

namespace sre
{
    // From -H_breve_{k+1} J, teamReturnPath forms the symmetric return-path matrix
    // J G_k = (tau ζ_{k+1})^2 J H_breve_{k+1} of (22a)-(22c) and (25). On multi-mode superblocks, only slot zero of
    // the upper superblock enters G_k.
    template <class Real, class Matrix, int Pair, int Stride, bool Padded, int W>
    SRE_HD void teamReturnPath(const Team<W> &team, std::type_identity_t<Real> scale, Matrix effective,
                               Tile<Real, Pair, Pair, Stride, false, Padded> out)
    {
        constexpr int N = Pair / 2, States = Matrix::Rows / 2;
        auto slot = [&](int row, int column) { return effective.template block<N, N>(row * States, column * States); };
#ifdef __CUDA_ARCH__
        // Writing whole 4-scalar packets across the row avoids partial L2 cache sector writes at the quadrant split.
        if constexpr (Team<W>::Block)
        {
            constexpr int PerRow = (Pair + kPacket - 1) / kPacket;
            for (int packet = team.lane; packet < Pair * PerRow; packet += W)
            {
                const int r = packet / PerRow, first = packet % PerRow * kPacket;
                Real entries[kPacket] = {};
#pragma unroll
                for (int q = 0; q < kPacket; ++q)
                {
                    const int c = first + q;
                    if (c >= Pair) continue;
                    const int row = r / N, column = c / N;
                    entries[q] = (row == column ? -scale : scale) * slot(1 - row, 1 - column)(r % N, c % N);
                }
                storePacket<kPacket>(entries, out.entries + r * Stride + first);
            }
            team.sync();
            return;
        }
#endif
        for (int half = 0; half < 4; ++half)
        {
            const int row = half / 2, column = half % 2;
            teamCopyScaledInPass(team, out.quadrant(row, column), row == column ? -scale : scale,
                                 slot(1 - row, 1 - column));
        }
        team.sync();
    }

    // In (22c), X_{00} = 1/2 subtracts (tau / 2) I from Upsilon_0, which adds +(tau / 2) I to the off-diagonal
    // quadrants -Upsilon_0^T and -Upsilon_0 of J G_0.
    template <class Real, int Pair, int Stride, bool Padded, int W>
    SRE_HD void teamCloseReturnPath(const Team<W> &team, std::type_identity_t<Real> tau,
                                    Tile<Real, Pair, Pair, Stride, false, Padded> path)
    {
        teamShiftDiagonalInPass(team, path.quadrant(0, 1), Real(0.5) * tau);
        teamShiftDiagonalInPass(team, path.quadrant(1, 0), Real(0.5) * tau);
        team.sync();
    }
} // namespace sre
