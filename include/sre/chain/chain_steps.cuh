#pragma once

#include "sre/team/team_riccati_kalman.cuh"

namespace sre
{
    // Each chain step eliminates one mode or superblock with Hamiltonian H against return path G. Calling apply forms
    // the effective Hamiltonian H_breve, and respond forms R = (I + H G)^{-1} T = T - H_breve G T.

    // ResolventStep factors the symplectic resolvent in (26) in transposed form so banded view superblocks can extract
    // R and slot zero of H_breve_k directly without forming the full superblock Hamiltonian.
    struct ResolventStep
    {
        template <class Real, int N, int W>
        using Work = ResolventWork<Real, N, W>;
        static constexpr bool KeepsResolvent = true;

        template <int N, class Real, int W, class ReturnPath>
        SRE_HD static void apply(const Team<W> &team, HamiltonianView<N, const Real, W> hamiltonian,
                                 const ReturnPath &return_path, Work<Real, N, W> &work,
                                 HamiltonianView<N, Real, W> effective)
        {
            teamResolventStep(team, hamiltonian, return_path, work, effective);
        }
        template <int N, class Real, int W, class ReturnPath, class Columns>
        SRE_HD static void respond(const Team<W> &team, const ReturnPath &, Work<Real, N, W> &work,
                                   HamiltonianView<N, Real, W>, Columns coupling, Columns, Columns rates)
        {
            teamAssign(team, rates, transpose(work.resolvent.tile()) * coupling);
        }
    };

    // RiccatiKalmanStep evaluates the factored Spectral Riccati Equations in (22).
    // Pivoting the Kalman update on I + Upsilon_k A_hat_k admits singular or indefinite curvature at half the matrix
    // dimension of (26).
    struct RiccatiKalmanStep
    {
        template <class Real, int N, int W>
        using Work = RiccatiKalmanWork<Real, N, W>;
        static constexpr bool KeepsResolvent = false;

        template <int N, class Real, int W, class ReturnPath>
        SRE_HD static void apply(const Team<W> &team, HamiltonianView<N, const Real, W> hamiltonian,
                                 const ReturnPath &return_path, Work<Real, N, W> &work,
                                 HamiltonianView<N, Real, W> effective)
        {
            teamRiccatiKalmanStep(team, hamiltonian, return_path.blocks(), work, effective);
        }
        // Staging J G T in image lets BandedViewChain reuse it directly in T^* G R.
        template <int N, class Real, int W, class ReturnPath, class Columns>
        SRE_HD static void respond(const Team<W> &team, const ReturnPath &return_path, Work<Real, N, W> &,
                                   HamiltonianView<N, Real, W> effective, Columns coupling, Columns image,
                                   Columns rates)
        {
            return_path.applySwapped(team, coupling, image);
            teamCopy(team, rates, coupling);
            teamAddProductOfSwapped(team, effective, image, rates);
        }
    };
} // namespace sre
