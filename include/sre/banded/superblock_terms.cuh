#pragma once

#include "sre/banded/chain_coefficients.hpp"
#include "sre/banded/superblock_geometry.hpp"
#include "sre/team/team_hamiltonian.cuh"

#include <utility>

namespace sre
{
    // LocalModes packs the Rho retained Legendre modes H_tilde_k of (46) for one inter-node view.
    template <class Real, int N, int Rho, int W>
    struct LocalModes
    {
        TeamTile<Real, Rho * 3 * N, N, W> blocks;

        SRE_HD_PART operator LocalModes<const Real, N, Rho, W>() const
            requires(!std::is_const_v<Real>)
        {
            return {blocks};
        }
        SRE_HD_PART HamiltonianView<N, Real, W> operator[](int k) const
        {
            return {blocks.template rows<3 * N>(3 * N * k)};
        }
    };

    // In (42), block (row_mode, column_mode) of Omega accumulates sum_k P_k(J)_{row, column} H_tilde_k.
    template <int Rho, int Depth, class Real, int N, class Out, int... K, int W>
    SRE_HD_PART void addModesInPass(const Team<W> &team, ChainCoefficients<Real, Rho, Depth> coefficients,
                                    LocalModes<const Real, N, Rho, W> modes, int row_mode, int column_mode, int block,
                                    Out out, std::integer_sequence<int, K...>)
    {
        const Real scales[Rho] = {coefficients.convolution(K, row_mode, column_mode)...};
        teamForEntriesInPass(
            team, [&](auto &sum, const auto &...mode) { ((sum += scales[K] * mode), ...); }, out,
            modes[K].blocks.template rows<N>(block * N)...);
    }

    template <int N, int Rho, int Depth, class Real, int W>
    SRE_HD void addMeanData(const Team<W> &team, ChainCoefficients<Real, Rho, Depth> coefficients,
                            LocalModes<const Real, N, Rho, W> modes, HamiltonianView<N, Real, W> hamiltonian)
    {
        for (int block = 0; block < 3; ++block)
            addModesInPass(team, coefficients, modes, 0, 0, block, hamiltonian.blocks.template rows<N>(block * N),
                           std::make_integer_sequence<int, Rho>{});
        team.sync();
    }

    template <int N, int Rho, int Depth, int Padding, class Real, int W>
    SRE_HD void addSuperblockData(const Team<W> &team, ChainCoefficients<Real, Rho, Depth> coefficients,
                                  LocalModes<const Real, N, Rho, W> modes, int superblock,
                                  HamiltonianView<SuperblockGeometry<N, Rho, Depth, Padding>::Padded, Real, W> data)
    {
        using Geometry = SuperblockGeometry<N, Rho, Depth, Padding>;
        for (int block = 0; block < 3; ++block)
            Geometry::forHeldSlots(
                superblock,
                [&](int row_slot, int row_mode)
                {
                    Geometry::forHeldSlots(
                        superblock,
                        [&](int column_slot, int column_mode)
                        {
                            addModesInPass(team, coefficients, modes, row_mode, column_mode, block,
                                           data.blocks.template block<N, N>(block * Geometry::Padded + row_slot * N,
                                                                            column_slot * N),
                                           std::make_integer_sequence<int, Rho>{});
                        });
                });
        team.sync();
    }

    // Superblock K couples to superblock K - 1 through Omega_{K, K-1}, while superblock 1 couples to the mean mode and
    // appends the identity embedding of local forcing modes 1 through Rho - 1.
    template <int N, int Rho, int Depth, int Padding, bool First, class Real, int Columns, int Stride, bool Padded,
              int W>
    SRE_HD void superblockCoupling(
        const Team<W> &team, ChainCoefficients<Real, Rho, Depth> coefficients, LocalModes<const Real, N, Rho, W> modes,
        int superblock,
        Tile<Real, SuperblockGeometry<N, Rho, Depth, Padding>::Size, Columns, Stride, false, Padded> coupling)
    {
        using Geometry = SuperblockGeometry<N, Rho, Depth, Padding>;
        constexpr int P = Geometry::Padded, Half = First ? N : P;
        teamZeroInPass(team, coupling);
        team.sync();
        Geometry::forHeldSlots(
            superblock,
            [&](int row_slot, int row_mode)
            {
                const auto states = coupling.template rows<N>(row_slot * N),
                           costates = coupling.template rows<N>(P + row_slot * N);
                auto couple = [&](int column_slot, int column_mode)
                {
                    const int column = column_slot * N;
                    for (int k = row_mode - column_mode; k < Rho; ++k)
                    {
                        const Real scale = coefficients.convolution(k, row_mode, column_mode);
                        const HamiltonianView<N, const Real, W> mode = modes[k];
                        teamAddScaledInPass(team, states.template block<N, N>(0, column), scale, mode.drift());
                        teamAddScaledInPass(team, states.template block<N, N>(0, Half + column), -scale,
                                            mode.authority());
                        teamAddScaledInPass(team, costates.template block<N, N>(0, column), -scale, mode.curvature());
                        teamAddScaledInPass(team, costates.template block<N, N>(0, Half + column), -scale,
                                            transpose(mode.drift()));
                    }
                };
                if constexpr (First)
                {
                    couple(0, 0);
                    if (row_mode >= Rho) return;
                    const int column = row_mode * 2 * N;
                    team.template forEach<N>([&](int i)
                                             { states(i, column + i) = costates(i, column + N + i) = Real(1); });
                }
                else Geometry::forHeldSlots(superblock - 1, couple);
            });
        team.sync();
    }
} // namespace sre
