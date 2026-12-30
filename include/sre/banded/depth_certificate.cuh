#pragma once

#include "sre/banded/depth_majorant.cuh"
#include "sre/banded/superblock_terms.cuh"
#include "sre/banded/symplectic_balance.cuh"
#include "sre/linalg/double_float.hpp"
#include "sre/team/team_hamiltonian.cuh"
#include "sre/team/team_norms.cuh"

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
    // Tight Schatten-16 bounds are evaluated on the leading modes that dominate the majorant, while higher modes use
    // the Frobenius norm.
    inline constexpr int kSpectralModes = 3;

    // DepthCertificate chooses the shallowest superblock-aligned truncation depth whose certified perturbation of the
    // mean-mode system stays within one unit roundoff. Fixed-point sweeps first balance the local mean Hamiltonian in a
    // diagonal symplectic frame. Any positive frame preserves the rigor of the subsequent upward-rounded Schatten-16
    // and Frobenius norm bounds.
    template <int N, int Rho, int Depth>
    struct DepthCertificate
    {
        using Tables = DepthBoundTables<Rho, Depth>;
        using Candidates = FixedCandidateDepths<Rho, Depth>;
        static constexpr int Pair = 2 * N, Dense = Pair * Pair;
        static_assert(Pair < 2048, "kProductRounding assumes Pair u < 2^-13");
        // In FP32, squaring M^T M incurs at most kProductRounding ||M||_F^2 + kUnderflow Frobenius rounding error,
        // including subnormal underflow.
        static constexpr float kProductRounding = Pair * 0x1p-24f * (1.0f + 0x1p-10f);
        static constexpr float kUnderflow = Pair * Pair * 0x1p-149f;

        template <int W>
        struct Work
        {
            TeamArray<float, Tables::WorkSize, W> bound;
            TeamMatrix<float, Pair, Pair, W> b, product, square;
            BalanceWork<N, W> balance;
            SRE_HD explicit Work(TeamArena<W> &arena)
                : bound(arena), b(arena), product(arena), square(arena), balance(arena)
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
            symplecticBalance(team, b, work.product.tile(), work.balance);
            for (int k = 0; k < Rho; ++k)
            {
                if (k > 0) loadMode(team, modes[k], tau, b);
                scaleByFrame(team, b, work.balance);
                const float norm = teamFrobenius(team, b);
                const float load_error = __fmaf_ru(kModeRounding, norm, kUnderflow);
                if (k >= kSpectralModes)
                {
                    norm_bounds[k] = __fadd_ru(norm, load_error);
                    continue;
                }
                int e;
                frexpf(norm, &e);
                const float down = ldexpf(1.0f, -e);
                teamForEntries(team, [down](auto &x) { x *= down; }, b);
                const float scaled_norm = teamFrobenius(team, b);
                const float scaled = __fadd_ru(fminf(spectralBound(team, scaled_norm, work), scaled_norm), kUnderflow);
                norm_bounds[k] = __fadd_ru(ldexpf(scaled, e), load_error);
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

        // Three squarings M_{i+1} = M_i^T M_i bound ||M_0||_2 <= sqrt(e_0 + sqrt(e_1 + sqrt(e_2 + ||M_3||_F))), where
        // e_i bounds the rounding error of squaring M_i.
        template <int W>
        SRE_DEVICE static float spectralBound(const Team<W> &team, float norm, Work<W> &work)
        {
            Matrix<W> in = work.b.tile(), out = work.product.tile(), spare = work.square.tile();
            float e[3];
            for (int s = 0; s < 3; ++s)
            {
                e[s] = __fmaf_ru(kProductRounding, __fmul_ru(norm, norm), kUnderflow);
                teamAssignGram(team, out, in);
                norm = teamFrobenius(team, out);
                const Matrix<W> next = s == 0 ? spare : in;
                in = out;
                out = next;
            }
            float bound = __fsqrt_ru(__fadd_ru(norm, e[2]));
            bound = __fsqrt_ru(__fadd_ru(bound, e[1]));
            return __fsqrt_ru(__fadd_ru(bound, e[0]));
        }
    };
} // namespace sre
