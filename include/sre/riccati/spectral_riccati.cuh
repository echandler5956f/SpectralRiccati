#pragma once

#include "sre/team/tile_entries.cuh"
#include "sre/team/tile_products.cuh"

namespace sre
{
    // At each degree, condensing a mode's Hamiltonian H of (17) against the return-path matrix G_k of (25) forms the
    // effective Hamiltonian H_breve_k = (I + H G_k)^{-1} H in (26) (calligraphic H and G_k in the paper, not the nodal
    // constraint blocks G^x, G^u of (5)). Both classes below work with the symmetric matrices -H J and J G_k, whose
    // N x N quadrants sit as
    //
    //     -H J = [ -N    -A ]     J G_k = [ -Xi_k        -Upsilon_k^T ]
    //            [ -A^T   Q ]             [ -Upsilon_k    Pi_k        ]
    //
    // and write -H_breve_k J in the same layout. Both steps read path before writing effective, so the two tiles may
    // share storage.

    // ResolventStep evaluates the Hamiltonian resolvent (26) directly through a single 2N x 2N inversion.
    template <int N, class Real, int W>
    class ResolventStep
    {
    public:
        SRE_HD explicit ResolventStep(TeamArena<W> &arena) : pivot_(arena) {}

        SRE_HD void apply(const Team<W> &team, TeamTile<const Real, 2 * N, 2 * N, W> hamiltonian,
                          TeamTile<const Real, 2 * N, 2 * N, W> path, TeamTile<Real, 2 * N, 2 * N, W> effective)
        {
            const auto resolvent = pivot_.tile();
            teamAssign(team, resolvent, path * hamiltonian);
            teamShiftDiagonal(team, resolvent, Real(1));
            teamInverse(team, resolvent);
            teamAssign(team, effective, hamiltonian * resolvent);
            teamSymmetrize(team, effective);
        }

    private:
        TeamMatrix<Real, 2 * N, 2 * N, W> pivot_;
    };

    // RiccatiKalmanStep evaluates the regulator and Kalman steps (22d)-(22i) through three N x N inversions. In
    // (22g)-(22i), the Kalman update is written under Q_hat > 0 using Q_hat^{-1} and Q_breve^{-1}, which fail when an
    // unpenalized state or exact Hessian leaves Q_hat singular. We therefore factor Q_hat^{-1} out of the update and
    // pivot instead on the observation map C = I + Upsilon A_hat and K = C^T + Q_hat C^{-1} S, with noise covariance
    // S = Upsilon N_hat Upsilon^T + Pi. On short views, C = I + O(tau_j) stays close to the identity.
    template <int N, class Real, int W>
    class RiccatiKalmanStep
    {
    public:
        SRE_HD explicit RiccatiKalmanStep(TeamArena<W> &arena)
            : regulated_(arena), echoed_(arena), numerators_(arena), regulator_pivot_(arena), state_value_(arena),
              observation_inverse_(arena), innovation_(arena), kalman_pivot_(arena), product_(arena)
        {
        }

        SRE_HD void apply(const Team<W> &team, TeamTile<const Real, 2 * N, 2 * N, W> hamiltonian,
                          TeamTile<const Real, 2 * N, 2 * N, W> path, TeamTile<Real, 2 * N, 2 * N, W> effective)
        {
            const auto minus_Xi = path.quadrant(0, 0), minus_Upsilon = path.quadrant(1, 0), Pi = path.quadrant(1, 1);
            const auto scratch = product_.tile();

            // Execute the regulator Riccati step (22d)-(22f) through (I + N Xi_k)^{-1} to form Q_hat, A_hat, N_hat.
            const auto M = regulator_pivot_.tile(), Q_hat = state_value_.tile();
            const auto minus_NA_hat = regulated_.tile();
            const auto minus_N_hat = minus_NA_hat.template block<N, N>(0, 0),
                       minus_A_hat = minus_NA_hat.template block<N, N>(0, N);
            teamAssign(team, M, hamiltonian.quadrant(0, 0) * minus_Xi);
            teamShiftDiagonal(team, M, Real(1));
            teamInverse(team, M);
            teamAssign(team, minus_NA_hat, M * hamiltonian.template rows<N>(0));
            teamAssign(team, scratch, minus_Xi * minus_A_hat);
            teamAssign(team, Q_hat, hamiltonian.quadrant(1, 1) - transpose(hamiltonian.quadrant(0, 1)) * scratch);

            // Form observation map C = I + Upsilon A_hat and noise covariance S = Upsilon N_hat Upsilon^T + Pi.
            const auto echo = echoed_.tile();
            const auto Upsilon_N_hat = echo.template block<N, N>(0, 0), C = echo.template block<N, N>(0, N);
            const auto C_inverse = observation_inverse_.tile(), S = innovation_.tile();
            teamAssign(team, echo, minus_Upsilon * minus_NA_hat);
            teamAssign(team, S, Pi - Upsilon_N_hat * transpose(minus_Upsilon));
            teamShiftDiagonal(team, C, Real(1));
            teamInverse(team, C_inverse, C);

            // Factoring Q_hat^{-1} out of (22g) and (22h) gives Q_breve = K^{-1} Q_hat C^{-1} and
            // A_breve^T = K^{-1} (A_hat^T + Q_hat C^{-1} Upsilon N_hat). Passing K_transposed through resolventIn
            // inverts K on column-pivoting GPU teams and K^T on row-pivoting CPU threads, weighting pivots by Q_hat.
            const auto minus_A = numerators_.tile().template rows<N>(0), Q = numerators_.tile().template rows<N>(N);
            const auto K_transposed = kalman_pivot_.tile(), K_inverse = scratch;
            teamAssign(team, Q, transpose(C_inverse) * Q_hat);
            teamAssign(team, K_transposed, C + S * Q);
            teamAssign(team, minus_A, minus_A_hat - transpose(Upsilon_N_hat) * Q);
            teamInverse(team, K_inverse, resolventIn<W>(K_transposed));
            teamAssign(team, effective.template block<2 * N, N>(0, N), numerators_.tile() * resolventIn<W>(K_inverse));

            // Substituting (22g) and (22h) into (22i) cancels Q_hat^{-1} and Q_breve^{-1}, leaving
            // N_breve = N_hat - A_hat C^{-1} (Upsilon N_hat - S A_breve^T) - (Upsilon N_hat)^T A_breve^T.
            const auto minus_A_breve = effective.quadrant(0, 1);
            const auto residual = scratch, state_response = Q_hat;
            teamAssign(team, residual, Upsilon_N_hat + S * transpose(minus_A_breve));
            teamAssign(team, state_response, C_inverse * residual);
            teamAssign(team, effective.quadrant(0, 0), minus_N_hat - minus_A_hat * state_response);
            teamSubtract(team, effective.quadrant(0, 0), transpose(Upsilon_N_hat) * transpose(minus_A_breve));
            teamCopy(team, effective.quadrant(1, 0), transpose(minus_A_breve));
        }

    private:
        TeamMatrix<Real, N, 2 * N, W> regulated_, echoed_;
        TeamMatrix<Real, 2 * N, N, W> numerators_;
        TeamMatrix<Real, N, N, W> regulator_pivot_, state_value_, observation_inverse_, innovation_, kalman_pivot_,
            product_;
    };
} // namespace sre
