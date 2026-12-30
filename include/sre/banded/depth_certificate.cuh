#pragma once

#include "sre/banded/depth_majorant.cuh"
#include "sre/banded/superblock_terms.cuh"
#include "sre/banded/symplectic_balance.cuh"
#include "sre/linalg/double_float.hpp"
#include "sre/team/team_hamiltonian.cuh"
#include "sre/team/team_norms.cuh"
#include "sre/team/team_spectral_bound.cuh"

#include <limits>

namespace sre
{
    template <class Real>
    inline constexpr float kUnitRoundoff = std::numeric_limits<Real>::epsilon() / 2;
    template <>
    inline constexpr float kUnitRoundoff<DoubleFloat> = 0x1p-48f;
    // Loading an entry of B_k = tau_j T^{-1} H_tilde_k T takes at most five FP32 roundings, and the factor 1 + 2^-10
    // absorbs their higher-order terms.
    inline constexpr float kModeRounding = 5 * 0x1p-24f * (1.0f + 0x1p-10f);

    // DepthCertificate chooses the shallowest superblock-aligned truncation depth whose certified perturbation of the
    // mean-mode system stays within one unit roundoff. Fixed-point sweeps first balance the local mean Hamiltonian in a
    // diagonal symplectic frame. Any positive frame preserves the rigor of the subsequent upward-rounded norm bounds.
    template <int N, int Rho, int Depth>
    struct DepthCertificate
    {
        using Tables = DepthBoundTables<Rho, Depth>;
        using Candidates = FixedCandidateDepths<Rho, Depth>;
        static constexpr int Pair = 2 * N;
        static constexpr float kUnderflow = Pair * Pair * 0x1p-149f;

        template <int W>
        struct Work
        {
            TeamArray<float, Tables::WorkSize, W> bound;
            TeamMatrix<float, Pair, Pair, W> b, squares;
            BalanceWork<N, W> balance;
            SpectralBoundWork<Pair, W> spectral;
            SRE_HD explicit Work(TeamArena<W> &arena)
                : bound(arena), b(arena), squares(arena), balance(arena), spectral(arena)
            {
            }
        };

        template <class Real, int W>
        SRE_DEVICE static int candidate(const Team<W> &team, Tables tables, LocalModes<const Real, N, Rho, W> modes,
                                        Real tau, Work<W> &work)
        {
            float norm_bounds[Rho];
            normBounds(team, modes, tau, work, norm_bounds);
            return teamCertifiedCandidate(team, tables, norm_bounds, kUnitRoundoff<Real>, work.bound.data());
        }

        template <class Real, int W>
        SRE_DEVICE static void normBounds(const Team<W> &team, LocalModes<const Real, N, Rho, W> modes, Real tau,
                                          Work<W> &work, float (&norm_bounds)[Rho])
        {
            const Matrix<W> b = work.b.tile();
            loadMode(team, modes[0], tau, b);
            symplecticBalance(team, b, work.squares.tile(), work.balance);
            for (int k = 0; k < Rho; ++k)
            {
                if (k > 0) loadMode(team, modes[k], tau, b);
                scaleByFrame(team, b, work.balance);
                const float frobenius = teamFrobenius(team, b);
                norm_bounds[k] = __fadd_ru(fminf(teamSpectralBound(team, b, work.spectral), frobenius),
                                           __fmaf_ru(kModeRounding, frobenius, kUnderflow));
            }
        }

    private:
        template <int W>
        using Matrix = TeamTile<float, Pair, Pair, W>;

        template <class Real, int W>
        SRE_DEVICE static void loadMode(const Team<W> &team, HamiltonianView<N, const Real, W> mode, Real tau,
                                        Matrix<W> b)
        {
            teamConvertScaledInPass(team, b.quadrant(0, 0), tau, mode.drift());
            teamConvertScaledInPass(team, b.quadrant(0, 1), -tau, mode.authority());
            teamConvertScaledInPass(team, b.quadrant(1, 0), -tau, mode.curvature());
            teamConvertScaledInPass(team, b.quadrant(1, 1), -tau, transpose(mode.drift()));
            team.sync();
        }
    };
} // namespace sre
