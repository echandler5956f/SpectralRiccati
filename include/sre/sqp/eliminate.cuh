#pragma once

#include "sre/linalg/packed_hamiltonian.hpp"
#include "sre/runtime/shared_count.hpp"
#include "sre/sqp/sqp_storage.hpp"
#include "sre/team/team_fields.cuh"
#include "sre/team/team_inertia.cuh"
#include "sre/team/tile_entries.cuh"
#include "sre/team/tile_products.cuh"

namespace sre
{
    // EliminateControls reduces each node's shifted LQ model in (2) to the Hamiltonian system in (17) and (40).
    // Forming the forcing directly from the Pontryagin stationarity residuals makes the right-hand side vanish at a KKT
    // root. Relative Krylov tolerances then suffer no cancellation floor near convergence.
    // Feasibility restoration substitutes unit state and control curvature with zero cost gradients.
    template <int N, int M, class K>
    struct EliminateControls
    {
        SqpState<N, M, K> state;

        template <int W>
        struct Work
        {
            TeamMatrix<double, N, 1, W> gradient, state_forcing, costate_residual;
            TeamMatrix<double, M, 1, W> control_shift, control_residual;
            TeamMatrix<double, N, N, W> drift, authority, curvature;
            TeamMatrix<double, M, M, W> inverse, count;
            TeamMatrix<double, M, N, W> shift;
            TeamMatrix<double, N, M, W> spread, control_jacobian, cross_hessian;
            SRE_HD explicit Work(TeamArena<W> &arena)
                : gradient(arena), state_forcing(arena), costate_residual(arena), control_shift(arena),
                  control_residual(arena), drift(arena), authority(arena), curvature(arena), inverse(arena),
                  count(arena), shift(arena), spread(arena), control_jacobian(arena), cross_hessian(arena)
            {
            }
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int i, Work<W> &w) const
        {
            const SqpArrays<N, M, K> &a = state.a;
            const long s = a.stages;
            const double delta = state.control.shifts[b];
            const TeamTile<double, N, N, W> drift = w.drift.tile(), authority = w.authority.tile(),
                                            curvature = w.curvature.tile();
            const TeamTile<double, N, M, W> control_jacobian = w.control_jacobian.tile(),
                                            cross_hessian = w.cross_hessian.tile(), spread = w.spread.tile();
            const TeamTile<double, M, M, W> inverse = w.inverse.tile(), count = w.count.tile();
            const TeamTile<double, M, N, W> shift = w.shift.tile();
            const TeamTile<double, M, 1, W> control_residual = w.control_residual.tile(),
                                            control_shift = w.control_shift.tile();
            const TeamTile<double, N, 1, W> costate_residual = w.costate_residual.tile(), gradient = w.gradient.tile(),
                                            state_forcing = w.state_forcing.tile();
            teamLoad(team, a.state_jacobians.at(b, s, i), drift);
            teamLoad(team, a.control_jacobians.at(b, s, i), control_jacobian);
            teamLoad(team, a.state_hessians.at(b, s, i), curvature);
            teamLoad(team, a.control_hessians.at(b, s, i), inverse);
            teamLoad(team, a.cross_hessians.at(b, s, i), cross_hessian);
            teamLoad(team, a.control_residuals.at(b, s, i), control_residual);
            teamLoad(team, a.costate_residuals.at(b, s, i), costate_residual);
            if (state.control.restoring[b])
            {
                teamIdentity(team, curvature);
                teamIdentity(team, inverse);
                teamZeroInPass(team, cross_hessian);
                team.template forEach<M>([&](int r) { control_residual[r] -= a.control_gradients(b, r, s, i); });
                team.template forEach<N>([&](int r) { costate_residual[r] -= a.state_gradients(b, r, s, i); });
                team.sync();
            }
            teamShiftDiagonalInPass(team, curvature, delta);
            teamShiftDiagonalInPass(team, inverse, delta);
            team.sync();
            teamCopy(team, count, inverse);
            const int negative = teamNegativeEigenvalues(team, count);
            if (team.lane == 0 && negative > 0) addShared(state.control.control_counts + b, negative);
            teamInverse(team, inverse);
            teamAssign(team, shift, inverse * transpose(cross_hessian));
            teamAssign(team, spread, control_jacobian * inverse);
            teamAssign(team, authority, spread * transpose(control_jacobian));
            teamSubtract(team, drift, control_jacobian * shift);
            teamSubtract(team, curvature, cross_hessian * shift);
            teamAssign(team, control_shift, inverse * control_residual);
            teamCopy(team, gradient, costate_residual);
            teamSubtract(team, gradient, cross_hessian * control_shift);
            teamLoad(team, a.defects.at(b, s, i), state_forcing);
            teamSubtract(team, state_forcing, control_jacobian * control_shift);
            const auto h = a.hamiltonians.at(b, s, i);
            constexpr int Dense = N * N, Triangle = TriangleSize<N>;
            teamStore(team, drift, h.template part<Dense>(0));
            teamStore(team, authority, h.template part<Triangle>(Dense));
            teamStore(team, curvature, h.template part<Triangle>(Dense + Triangle));
            team.template forEach<N>(
                [&](int r)
                {
                    a.forcing(b, r, s, i) = state_forcing[r];
                    a.forcing(b, N + r, s, i) = -gradient[r];
                });
            teamStore(team, inverse, a.inverse_control_hessians.at(b, s, i));
            team.sync();
        }
    };
} // namespace sre
