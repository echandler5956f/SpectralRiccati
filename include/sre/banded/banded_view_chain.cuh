#pragma once

#include "sre/banded/superblock_congruence.cuh"
#include "sre/banded/superblock_return_path.cuh"
#include "sre/banded/superblock_terms.cuh"
#include "sre/team/team_hamiltonian.cuh"

#include <algorithm>
#include <type_traits>

namespace sre
{
    // BandedViewChain executes the degree-domain view condensation of Section VI-C and Algorithm 2 on the truncated
    // modal system (42), folding one superblock per step in place of the single degree in (45). Superblock K + 1 passes
    // down its return path G, effective Hamiltonian H_breve, and transformed coupling T = Y^* Omega_{K+1,K}. With
    // response R = T - H_breve G T, elimination shifts Omega_{K,K} by T^* G R and adds slot zero of (tau_j zeta)^2
    // H_breve to top slot L of superblock K's return path (25). A single cross-coupling C = e_L tau_j zeta e_0^T R
    // survives between slot zero above and top slot L of superblock K. With Y = (I + C)^{-1}, matching U_k^{-1} in
    // Section VI-C, the symplectic congruence Y^* H Y removes that cross term so Step evaluates (26) at every level.
    // Local forcing modes ride through superblock 1 as extra coupling columns before closeMean closes mode zero at
    // Q_f = 0. On cluster teams, rank 0 inverts the next level's I + C concurrently with the downward matrix products.
    template <class Step, int N, int Rho, int Depth, int Padding>
    struct BandedViewChain
    {
        using Geometry = SuperblockGeometry<N, Rho, Depth, Padding>;
        static constexpr int P = Geometry::Padded, Size = Geometry::Size, L = Geometry::Last * N, Pair = 2 * N;
        static constexpr int MeanColumns = Pair * Rho, MaxColumns = std::max(Size, MeanColumns);
        template <class Real>
        using Coefficients = LegendreOperators<Real, Rho, Depth>;

        template <class Real, int W>
        struct Work
        {
            TeamMatrix<Real, 3 * P, P, W> hamiltonian, return_path, effective;
            TeamMatrix<Real, Size, MaxColumns, W> coupling, image, rates;
            TeamMatrix<Real, Pair, MaxColumns, W> cross;
            TeamMatrix<Real, Pair, MeanColumns, W> forcing;
            TeamMatrix<Real, 3 * N, N, W> above;
            CongruenceWork<Real, P, N, W> congruence;
            typename Step::template Work<Real, P, W> step;
            typename Step::template Work<Real, N, W> mean_step;

            SRE_HD explicit Work(TeamArena<W> &arena)
                : hamiltonian(arena), return_path(arena), effective(arena), coupling(arena), image(arena), rates(arena),
                  cross(arena), forcing(arena), above(arena), congruence(arena), step(arena), mean_step(arena)
            {
            }
            template <int States>
            SRE_HD HamiltonianView<States, Real, W> data()
            {
                return {{hamiltonian.array.data()}};
            }
        };

        template <class Real, int W>
        SRE_HD static void condense(const Team<W> &team, Coefficients<Real> coefficients,
                                    LocalModes<const Real, N, Rho, W> modes, Real tau, int top, Work<Real, W> &work,
                                    HamiltonianView<N, Real, W> effective,
                                    TeamTile<Real, Pair, MeanColumns, W> forcing_maps)
        {
            teamZeroInPass(team, work.hamiltonian.tile());
            team.sync();
            for (int superblock = top; superblock >= 2; --superblock)
                condenseSuperblock<false>(team, coefficients, modes, superblock, tau, superblock < top, work);
            condenseSuperblock<true>(team, coefficients, modes, 1, tau, top > 1, work);
            closeMean(team, coefficients, modes, tau, work, effective, forcing_maps);
        }

    private:
        template <class Real, int W, bool First>
        using CouplingTile = TeamTile<Real, Size, First ? MeanColumns : Size, W>;
        template <class Real, int W, bool First>
        using CrossTile = TeamTile<Real, Pair, First ? MeanColumns : Size, W>;

        template <bool First, class Real, int W>
        SRE_HD static void condenseSuperblock(const Team<W> &team, Coefficients<Real> coefficients,
                                              LocalModes<const Real, N, Rho, W> modes, int superblock, Real tau,
                                              bool has_cross, Work<Real, W> &work)
        {
            const Real weight = tau * coefficients.integrationWeight(Geometry::mode(superblock, 0));
            const CrossTile<Real, W, First> cross{work.cross.array.data()};
            // A single-mode top superblock has no internal integration, leaving only the downward cross row and return
            // path (tau_j zeta)^2 H_tilde_0.
            if constexpr (P == N)
                if (!has_cross)
                {
                    superblockCoupling<N, Rho, Depth, Padding, First>(team, coefficients, modes, superblock, cross);
                    teamForEntriesInPass(team, [weight](auto &x) { x *= weight; }, cross);
                    if constexpr (First) teamZeroInPass(team, work.forcing.tile());
                    teamCopyScaledInPass(team, work.above.tile(), weight * weight, modes[0].blocks);
                    team.sync();
                    return invertCongruence<First>(team, work);
                }
            const CouplingTile<Real, W, First> coupling{work.coupling.array.data()}, image{work.image.array.data()},
                rates{work.rates.array.data()};
            const HamiltonianView<P, Real, W> data = work.template data<P>(), effective{work.effective.tile()};
            const HamiltonianView<P, const Real, W> transformed_data = data;
            addSuperblockData<N, Rho, Depth, Padding>(team, coefficients, modes, superblock, data);
            const CrossTile<Real, W, false> cross_above{work.cross.array.data()};
            if (has_cross) applyCongruence<N>(team, cross_above, L, work.congruence, data);
            const SuperblockReturnPath<N, Rho, Depth, Padding, Real, W> return_path{
                coefficients, superblock, tau, has_cross, {work.above.tile()}, {work.return_path.tile()}};
            superblockCoupling<N, Rho, Depth, Padding, First>(team, coefficients, modes, superblock, coupling);
            eliminate(team, transformed_data, return_path, has_cross, coupling, image, work, effective);
            Step::respond(team, return_path, work.step, effective, coupling, image, rates);
            teamCopyScaledInPass(team, cross.template rows<N>(0), weight, rates.template rows<N>(0));
            teamCopyScaledInPass(team, cross.template rows<N>(N), weight, rates.template rows<N>(P));
            team.sync();
            // Skew-adjointness G^* = -G gives T^* G R = J^T T^T (J G R) = J^T (J G T)^T R, so either factor may carry
            // J G.
            if constexpr (Step::KeepsResolvent) return_path.applySwapped(team, rates, image);
            passReturnPath(team, transformed_data, weight * weight, work);
            if constexpr (Step::KeepsResolvent) returnData<First>(team, coupling, image, work);
            else returnData<First>(team, image, rates, work);
        }

        template <class Real, int W, class ReturnPath, class Coupling>
        SRE_HD static void eliminate(const Team<W> &team, HamiltonianView<P, const Real, W> data,
                                     const ReturnPath &return_path, bool has_cross, Coupling coupling, Coupling folded,
                                     Work<Real, W> &work, HamiltonianView<P, Real, W> effective)
        {
            if constexpr (Step::KeepsResolvent)
            {
                teamTransposedPivot(team, data, return_path, work.step);
                const auto resolvent = work.step.resolvent.tile();
                if constexpr (Team<W>::Cluster)
                {
                    if (team.rank() == 0) teamInverse(team.block(), resolvent);
                    else if (has_cross) applyAdjointSlice(team.block(), team.rank() - 1, folded, coupling, work);
                    return team.sync();
                }
                teamInverse(team, resolvent);
            }
            // A single-mode top superblock has no internal integration shifts or return path from above.
            else if (Geometry::TopModes == 1 && return_path.superblock == Geometry::Count)
                teamCopy(team, effective.blocks, data.blocks);
            else
            {
                return_path.assemble(team);
                Step::apply(team, data, return_path, work.step, effective);
            }
            if (has_cross) applyAdjoint<P>(team, work.congruence, L, folded, coupling);
        }

        template <class Real, int W, int Lanes, int Columns, int Stride, bool Padded>
        SRE_HD static void
        applyAdjointSlice(const Team<Lanes> &block, int slice, Tile<Real, Size, Columns, Stride, false, Padded> folded,
                          Tile<Real, Size, Columns, Stride, false, Padded> coupling, Work<Real, W> &work)
        {
            constexpr int Workers = Team<W>::Ranks - 1, Slice = ((Columns + Workers - 1) / Workers + 3) / 4 * 4;
            constexpr int Remainder = Columns - (Workers - 1) * Slice;
            auto apply = [&](auto folded_slice, auto columns)
            { applyAdjoint<P>(block, work.congruence, L, folded_slice, columns); };
            const int first = slice * Slice;
            if (slice + 1 < Workers)
                apply(folded.template block<Size, Slice>(0, first), coupling.template block<Size, Slice>(0, first));
            else
                apply(folded.template block<Size, Remainder>(0, first),
                      coupling.template block<Size, Remainder>(0, first));
        }

        template <class Real, int W>
        SRE_HD static void passReturnPath(const Team<W> &team, HamiltonianView<P, const Real, W> data, Real scale,
                                          Work<Real, W> &work)
        {
            const HamiltonianView<N, Real, W> above{work.above.tile()};
            if constexpr (Step::KeepsResolvent)
            {
                const auto resolvent = work.step.resolvent.tile();
                teamResolvedSlot(team, resolvent.template block<Size, N>(0, 0), resolvent.template block<Size, N>(0, P),
                                 data, above);
                teamForEntries(team, [scale](auto &x) { x *= scale; }, above.blocks);
            }
            else
            {
                const auto effective = work.effective.tile();
                for (int block = 0; block < 3; ++block)
                    teamCopyScaledInPass(team, above.blocks.template rows<N>(block * N), scale,
                                         effective.template block<N, N>(block * P, 0));
                team.sync();
            }
        }

        template <bool First, class Real, int W, class Columns>
        SRE_HD static void returnData(const Team<W> &team, Columns left, Columns right, Work<Real, W> &work)
        {
            constexpr int States = First ? N : P, Products = First && Rho > 1 ? 5 : 3;
            [[maybe_unused]] constexpr int ForcingColumns = MeanColumns - Pair;
            const HamiltonianView<States, Real, W> lower = work.template data<States>();
            const auto left_states = transpose(left.template block<Size, States>(0, 0)),
                       left_costates = transpose(left.template block<Size, States>(0, States));
            const auto right_states = right.template block<Size, States>(0, 0),
                       right_costates = right.template block<Size, States>(0, States);
            auto returnProduct = [&](const auto &block, int i)
            {
                if (i == 0) teamAssign(block, lower.drift(), -(left_costates * right_states));
                else if (i == 1) teamAssign(block, symmetric(lower.authority()), left_costates * right_costates);
                else if (i == 2) teamAssign(block, symmetric(lower.curvature()), -(left_states * right_states));
                else if constexpr (Products > 3)
                {
                    const auto right_forcing = right.template block<Size, ForcingColumns>(0, Pair);
                    const auto states = work.forcing.tile().template block<N, ForcingColumns>(0, Pair),
                               costates = work.forcing.tile().template block<N, ForcingColumns>(N, Pair);
                    if (i == 3) teamAssign(block, states, -(left_costates * right_forcing));
                    else teamAssign(block, costates, left_states * right_forcing);
                }
            };
            if constexpr (Team<W>::Cluster)
            {
                if (team.rank() == 0) invertCongruence<First>(team.block(), work);
                else
                    for (int i = team.rank() - 1; i < Products; i += Team<W>::Ranks - 1) returnProduct(team.block(), i);
                team.sync();
            }
            else
            {
                invertCongruence<First>(team, work);
                for (int i = 0; i < Products; ++i) returnProduct(team, i);
            }
            teamSymmetrizePair(team, lower.authority(), lower.curvature());
        }

        template <bool First, class Real, int W, int Lanes>
        SRE_HD static void invertCongruence(const Team<Lanes> &team, Work<Real, W> &work)
        {
            const CrossTile<Real, W, First> cross{work.cross.array.data()};
            congruenceInverse<First ? N : P>(team, cross, First ? 0 : L, work.congruence.inverse.tile());
        }

        template <class Real, int W>
        SRE_HD static void closeMean(const Team<W> &team, Coefficients<Real> coefficients,
                                     LocalModes<const Real, N, Rho, W> modes, Real tau, Work<Real, W> &work,
                                     HamiltonianView<N, Real, W> effective,
                                     TeamTile<Real, Pair, MeanColumns, W> forcing_maps)
        {
            const CrossTile<Real, W, true> cross{work.cross.array.data()};
            const HamiltonianView<N, Real, W> data = work.template data<N>(), above{work.above.tile()};
            const TeamTile<Real, Pair, MeanColumns, W> forcing = work.forcing.tile(), image{work.coupling.array.data()};
            addMeanData(team, coefficients, modes, data);
            // Gauss-Legendre symplecticity X_{00} = 1/2 shifts Upsilon_0 by -(tau / 2) I.
            teamShiftDiagonalInPass(team, above.drift(), Real(-0.5) * tau);
            teamIdentity(team, forcing.template block<Pair, Pair>(0, 0));
            applyCongruence<N>(team, cross, 0, work.congruence, data);
            applyAdjoint<N>(team, work.congruence, 0, image, forcing);
            if constexpr (Rho > 1)
            {
                constexpr int ForcingColumns = MeanColumns - Pair;
                teamSubtractHamiltonianProduct(team, data, cross.template block<Pair, ForcingColumns>(0, Pair),
                                               forcing.template block<Pair, ForcingColumns>(0, Pair));
            }
            const HamiltonianView<N, const Real, W> mean = data;
            const DenseReturnPath<N, Real, W> return_path{above};
            Step::apply(team, mean, return_path, work.mean_step, effective);
            Step::respond(team, return_path, work.mean_step, effective, forcing, image, forcing_maps);
        }
    };
} // namespace sre
