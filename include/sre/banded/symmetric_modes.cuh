#pragma once

#include "sre/banded/legendre_operators.hpp"
#include "sre/banded/local_modes.cuh"
#include "sre/banded/superblock_geometry.hpp"
#include "sre/team/tile_entries.cuh"

namespace sre
{
    // teamSymmetricModes converts the Rho local Hamiltonian modes of (46) into their symmetric form -H_tilde_{j,k} J.
    template <class Real, int N, int Rho, int W>
    struct SymmetricModes
    {
        static constexpr int Pair = 2 * N;
        TeamTile<Real, Rho * Pair, Pair, W> blocks;

        SRE_HD_PART TeamTile<Real, Pair, Pair, W> operator[](int k) const
        {
            return blocks.template rows<Pair>(k * Pair);
        }
    };

    template <class Real, int N, int Rho, int W>
    SRE_HD void teamSymmetricModes(const Team<W> &team, LocalModes<const Real, N, Rho, W> modes,
                                   SymmetricModes<Real, N, Rho, W> symmetric)
    {
        for (int k = 0; k < Rho; ++k)
        {
            const auto mode = symmetric[k];
            teamCopyScaledInPass(team, mode.quadrant(0, 0), Real(-1), modes[k].authority());
            teamCopyScaledInPass(team, mode.quadrant(0, 1), Real(-1), modes[k].drift());
            teamCopyScaledInPass(team, mode.quadrant(1, 0), Real(-1), transpose(modes[k].drift()));
            teamCopyInPass(team, mode.quadrant(1, 1), modes[k].curvature());
        }
        team.sync();
    }

    template <class Matrix>
    struct ScaledBlock
    {
        typename Matrix::Scalar scale;
        Matrix matrix;
    };

    // SymmetricBlocks forms the diagonal and subdiagonal superblocks of the spectral convolution Omega_tilde in (42).
    // Because P_k(J)_{m,l} vanishes when k < |m - l| or has opposite parity, each superblock at Rho <= 2 reduces to a
    // scalar multiple of a single local mode without workspace assembly.
    template <int N, int Rho, int Depth, class Real, int W>
    struct SymmetricBlocks
    {
        using Geometry = SuperblockGeometry<N, Rho, Depth>;
        static constexpr int P = Geometry::States;
        template <int Below>
        using CouplingTile = TeamTile<Real, 2 * P, 2 * Below, W>;
        template <int States>
        using HamiltonianTile = TeamTile<Real, 2 * States, 2 * States, W>;
        LegendreOperators<Real, Rho, Depth> operators;
        SymmetricModes<Real, N, Rho, W> modes;

        template <int States>
        SRE_HD HamiltonianTile<States> hamiltonian(const Team<W> &team, int superblock,
                                                   HamiltonianTile<States> storage) const
        {
            if constexpr (Rho <= 2) return modes[0];
            else
            {
                for (int row = 0; row < States / N; ++row)
                    for (int column = 0; column < States / N; ++column)
                        assignBlocks<States, States>(team, row, modeOf(superblock, row), column,
                                                     modeOf(superblock, column), Real(1), storage);
                team.sync();
                return storage;
            }
        }
        // Subdiagonal coupling negates modes[k] to supply +Omega_{K,K-1} J rather than -Omega_{K,K-1} J.
        template <int Below>
        SRE_HD ScaledBlock<CouplingTile<Below>> coupling(const Team<W> &team, int superblock,
                                                         CouplingTile<Below> storage) const
        {
            if constexpr (Rho == 2) return {-operators.convolution(1, superblock, superblock - 1), modes[1]};
            else
            {
                for (int row = 0; row < Geometry::Modes; ++row)
                    for (int column = 0; column < Below / N; ++column)
                        assignBlocks<P, Below>(team, row, modeOf(superblock, row), column,
                                               modeOf(superblock - 1, column), Real(-1), storage);
                team.sync();
                return {Real(1), storage};
            }
        }

    private:
        static constexpr int kNoMode = -1;
        SRE_HD static int modeOf(int superblock, int slot)
        {
            if (superblock == 0) return 0;
            return Geometry::holds(superblock, slot) ? Geometry::mode(superblock, slot) : kNoMode;
        }

        template <int Rows, int Columns>
        SRE_HD void assignBlocks(const Team<W> &team, int row_slot, int row_mode, int column_slot, int column_mode,
                                 Real sign, TeamTile<Real, 2 * Rows, 2 * Columns, W> out) const
        {
            const int offset = row_mode < column_mode ? column_mode - row_mode : row_mode - column_mode;
            const bool coupled = row_mode != kNoMode && column_mode != kNoMode && offset < Rho;
            for (int half = 0; half < 4; ++half)
            {
                const auto block =
                    out.template block<N, N>(half / 2 * Rows + row_slot * N, half % 2 * Columns + column_slot * N);
                if (!coupled) teamZeroInPass(team, block);
                for (int k = offset; coupled && k < Rho; k += 2)
                {
                    const Real scale = sign * operators.convolution(k, row_mode, column_mode);
                    const auto mode = modes[k].quadrant(half / 2, half % 2);
                    if (k == offset) teamCopyScaledInPass(team, block, scale, mode);
                    else teamAddScaledInPass(team, block, scale, mode);
                }
            }
        }
    };
} // namespace sre
