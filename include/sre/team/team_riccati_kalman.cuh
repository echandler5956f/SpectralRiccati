#pragma once

#include "sre/team/team_hamiltonian.cuh"

namespace sre
{
    template <class Real, int N, int W>
    struct RiccatiKalmanTiles
    {
        TeamTile<Real, N, N, W> regulator_inverse, closed_loop_drift, regulated_authority, state_curvature,
            observation_map, echoed_authority, weighted_inverse, kalman_pivot;
    };

    template <class Real, int N, int W>
    struct RiccatiKalmanWork
    {
        TeamMatrix<Real, N, N, W> regulator_inverse, closed_loop_drift, regulated_authority, state_curvature,
            observation_map, echoed_authority, weighted_inverse, kalman_pivot;

        SRE_HD explicit RiccatiKalmanWork(TeamArena<W> &arena)
            : regulator_inverse(arena), closed_loop_drift(arena), regulated_authority(arena), state_curvature(arena),
              observation_map(arena), echoed_authority(arena), weighted_inverse(arena), kalman_pivot(arena)
        {
        }
        SRE_HD RiccatiKalmanTiles<Real, N, W> tiles()
        {
            return {regulator_inverse.tile(), closed_loop_drift.tile(), regulated_authority.tile(),
                    state_curvature.tile(),   observation_map.tile(),   echoed_authority.tile(),
                    weighted_inverse.tile(),  kalman_pivot.tile()};
        }
    };

    // The regulator half-step in (22d)-(22f) forms M_k = I + N Xi_k and leaves A_hat_k, N_hat_k, and Q_hat_k in tiles.
    template <int N, class Real, int W>
    SRE_HD_PART void teamRegulatorRiccatiStep(const Team<W> &team, HamiltonianView<N, const Real, W> H,
                                              TeamTile<const Real, N, N, W> forward_feed,
                                              RiccatiKalmanTiles<Real, N, W> tiles,
                                              TeamTile<Real, N, N, W> penalized_drift)
    {
        teamIdentity(team, tiles.regulator_inverse);
        teamAdd(team, tiles.regulator_inverse, H.authority() * forward_feed);
        teamInverse(team, tiles.regulator_inverse);
        teamAssign(team, tiles.closed_loop_drift, tiles.regulator_inverse * H.drift());
        teamAssign(team, symmetric(tiles.regulated_authority), tiles.regulator_inverse * H.authority());
        teamSymmetrize(team, tiles.regulated_authority);

        teamAssign(team, penalized_drift, forward_feed * tiles.closed_loop_drift);
        teamCopy(team, tiles.state_curvature, H.curvature());
        teamAdd(team, symmetric(tiles.state_curvature), transpose(H.drift()) * penalized_drift);
        teamSymmetrize(team, tiles.state_curvature);
    }

    // Equation (22g) writes the Kalman update with Q_hat_k^{-1}, which fails when a cyclic coordinate leaves Q_hat_k
    // singular or an exact Hessian leaves it indefinite. Factoring Q_hat_k^{-1} out on the right pivots instead on
    // C_k = I + Upsilon_k A_hat_k and K_k = C_k^T + Q_hat_k C_k^{-1} S_k, with
    // S_k = Upsilon_k N_hat_k Upsilon_k^T + Pi_k. On short views C_k = I + O(tau_j) stays close to the identity. Both
    // N x N pivots use partial pivoting.
    template <int N, class Real, int W>
    SRE_HD_PART void teamKalmanUpdate(const Team<W> &team, TeamTile<const Real, N, N, W> echo,
                                      TeamTile<const Real, N, N, W> back_feed, RiccatiKalmanTiles<Real, N, W> tiles,
                                      HamiltonianView<N, Real, W> effective)
    {
        const TeamTile<Real, N, N, W> innovation_covariance = tiles.regulator_inverse;
        teamIdentity(team, tiles.observation_map);
        teamAdd(team, tiles.observation_map, echo * tiles.closed_loop_drift);
        teamAssign(team, tiles.echoed_authority, echo * tiles.regulated_authority);
        teamCopy(team, innovation_covariance, back_feed);
        teamAdd(team, innovation_covariance, tiles.echoed_authority * transpose(echo));

        teamCopy(team, tiles.kalman_pivot, transpose(tiles.observation_map));
        teamInverse(team, tiles.observation_map);
        teamAssign(team, tiles.weighted_inverse, tiles.state_curvature * tiles.observation_map);
        teamAdd(team, tiles.kalman_pivot, tiles.weighted_inverse * innovation_covariance);
        teamInverse(team, tiles.kalman_pivot);
        teamAssign(team, symmetric(effective.curvature()), tiles.kalman_pivot * tiles.weighted_inverse);
        teamSymmetrize(team, effective.curvature());

        const TeamTile<Real, N, N, W> gain_numerator = effective.authority();
        teamCopy(team, gain_numerator, transpose(tiles.closed_loop_drift));
        teamAdd(team, gain_numerator, tiles.weighted_inverse * tiles.echoed_authority);
        teamAssign(team, effective.drift(), transpose(gain_numerator) * transpose(tiles.kalman_pivot));

        const TeamTile<Real, N, N, W> residual = effective.authority(), state_response = tiles.state_curvature;
        teamCopy(team, residual, tiles.echoed_authority);
        teamSubtract(team, residual, innovation_covariance * transpose(effective.drift()));
        teamAssign(team, state_response, tiles.observation_map * residual);
        teamCopy(team, effective.authority(), tiles.regulated_authority);
        teamSubtract(team, symmetric(effective.authority()),
                     tiles.closed_loop_drift * state_response +
                         transpose(tiles.echoed_authority) * transpose(effective.drift()));
        teamSymmetrize(team, effective.authority());
    }

    // Algorithm 1 evaluates one mode of the Spectral Riccati Recursion (22) entirely through N x N block operations.
    template <int N, class Real, int W>
    SRE_HD void teamRiccatiKalmanStep(const Team<W> &team, HamiltonianView<N, const Real, W> H,
                                      HamiltonianView<N, const Real, W> G, RiccatiKalmanWork<Real, N, W> &work,
                                      HamiltonianView<N, Real, W> effective)
    {
        const RiccatiKalmanTiles<Real, N, W> tiles = work.tiles();
        teamRegulatorRiccatiStep(team, H, G.curvature(), tiles, effective.authority());
        teamKalmanUpdate(team, G.drift(), G.authority(), tiles, effective);
    }
} // namespace sre
