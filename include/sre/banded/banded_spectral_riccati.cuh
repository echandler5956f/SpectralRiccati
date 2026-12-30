#pragma once

#include "sre/banded/cross_elimination.cuh"
#include "sre/banded/symmetric_modes.cuh"
#include "sre/banded/symmetric_return_path.cuh"
#include "sre/riccati/return_path.cuh"
#include "sre/riccati/spectral_riccati.cuh"

#include <algorithm>
#include <type_traits>

namespace sre
{
    // BandedSpectralRiccati folds the local view system (42)-(45) of Section VI-C downward one superblock at a time,
    // storing every Hamiltonian block in symmetric form -H J. At each superblock, CrossElimination applies the
    // congruence from the level above so RiccatiKalmanStep can condense the diagonal block by (22d)-(22i) before
    // passing the Schur complement and slot-zero return path downward. At mode zero, closeMean folds the view at
    // Q_f = 0 into the condensed Hamiltonian H_breve_j and forcing maps of (47) for Algorithm 2.
    template <int N, int Rho, int Depth>
    struct BandedSpectralRiccati
    {
        using Geometry = SuperblockGeometry<N, Rho, Depth>;
        static constexpr int P = Geometry::States, Size = Geometry::Size, Pair = 2 * N;
        static constexpr int MeanColumns = Pair * Rho, Forcings = Rho > 1 ? Size : 1,
                             CouplingColumns = Rho == 2 ? 1 : Size;
        static constexpr int AssembledSize = P > N ? Size : 1;
        template <class Real>
        using Operators = LegendreOperators<Real, Rho, Depth>;

        struct EmptyStep
        {
            template <class Arena>
            SRE_HD explicit EmptyStep(Arena &)
            {
            }
        };
        template <class Real, int W>
        using MeanStep = std::conditional_t<P == N, EmptyStep, RiccatiKalmanStep<N, Real, W>>;

        template <class Real, int W>
        struct Work
        {
            using Cross = CrossElimination<Real, N, P, W>;
            TeamMatrix<Real, Rho * Pair, Pair, W> modes;
            TeamMatrix<Real, Size, CouplingColumns, W> assembled_coupling;
            // Each superblock step reuses these four scratch tiles across congruence, Riccati-Kalman condensation, and
            // cross-factorization.
            TeamMatrix<Real, Size, Size, W> hamiltonian, images, rates;
            TeamMatrix<Real, std::max(Size, Cross::WorkRows), Size, W> adjoints;
            TeamMatrix<Real, Pair, Pair, W> above;
            Cross cross;
            TeamMatrix<Real, Forcings, Pair, W> forcing;
            TeamMatrix<Real, Forcings, Forcings, W> response;
            TeamMatrix<Real, AssembledSize, AssembledSize, W> assembled_adjoint, assembled_path;
            RiccatiKalmanStep<P, Real, W> step;
            MeanStep<Real, W> mean_step;

            SRE_HD explicit Work(TeamArena<W> &arena)
                : modes(arena), assembled_coupling(arena), hamiltonian(arena), images(arena), rates(arena),
                  adjoints(arena), above(arena), cross(arena), forcing(arena), response(arena),
                  assembled_adjoint(arena), assembled_path(arena), step(arena), mean_step(arena)
            {
            }
        };

        template <class Real, int W>
        SRE_HD static void condense(const Team<W> &team, Operators<Real> operators,
                                    LocalModes<const Real, N, Rho, W> modes, Real tau, int top, Work<Real, W> &work,
                                    HamiltonianView<N, Real, W> effective,
                                    TeamTile<Real, MeanColumns, Pair, W> transposed_maps)
        {
            const Blocks<Real, W> blocks{operators, {work.modes.tile()}};
            teamSymmetricModes(team, modes, blocks.modes);
            auto hamiltonian = blocks.template hamiltonian<P>(team, top, work.hamiltonian.tile());
            for (int superblock = top; superblock >= 2; --superblock)
                hamiltonian = eliminate<P>(team, blocks, superblock, tau, superblock < top, hamiltonian, work);
            const PairTile<Real, W> mean = eliminate<N>(team, blocks, 1, tau, top > 1, hamiltonian, work);
            closeMean(team, tau, tau * operators.integrationWeight(1), mean, work, effective, transposed_maps);
        }

    private:
        template <class Real, int W>
        using Blocks = SymmetricBlocks<N, Rho, Depth, Real, W>;
        template <class Real, int W>
        using SquareTile = TeamTile<Real, Size, Size, W>;
        template <class Real, int W>
        using PairTile = TeamTile<Real, Pair, Pair, W>;

        template <int Below, class Real, int W>
        SRE_HD static TeamTile<Real, 2 * Below, 2 * Below, W>
        eliminate(const Team<W> &team, const Blocks<Real, W> &blocks, int superblock, Real tau, bool has_above,
                  SquareTile<Real, W> hamiltonian, Work<Real, W> &work)
        {
            using Columns = TeamTile<Real, Size, 2 * Below, W>;
            const Real tau_zeta = tau * blocks.operators.integrationWeight(Geometry::mode(superblock, 0));
            const auto coupling =
                blocks.template coupling<Below>(team, superblock, {work.assembled_coupling.array.data()});
            const TeamTile<Real, 2 * Below, 2 * Below, W> hamiltonian_below{work.hamiltonian.array.data()};
            const SquareTile<Real, W> square_adjoints{work.adjoints.array.data()}, square_images = work.images.tile();
            if constexpr (P == N)
                if (!has_above)
                {
                    // A single-mode top superblock has no internal integration shifts or return path from above, so
                    // H_breve = H.
                    teamReturnPath(team, tau_zeta * tau_zeta, hamiltonian, work.above.tile());
                    if (Rho > 1 && superblock == 1)
                    {
                        teamZeroInPass(team, work.forcing.tile());
                        teamIdentity(team, work.response.tile());
                    }
                    work.cross.factor(team, tau_zeta * coupling.scale, coupling.matrix, square_images, square_adjoints);
                    return blocks.template hamiltonian<Below>(team, superblock - 1, hamiltonian_below);
                }
            const SymmetricReturnPath<N, Rho, Depth, Real, W> path{blocks.operators, superblock, tau, has_above,
                                                                   work.above.tile()};
            // Apply the congruence from the superblock above (Section VI-C) and condense the diagonal block by
            // (22d)-(22i).
            const SquareTile<Real, W> transformed = square_images, effective = work.hamiltonian.tile();
            if (has_above)
            {
                work.cross.solveAdjoint(team, Real(1), hamiltonian, square_adjoints);
                work.cross.solveAdjointRight(team, square_adjoints, transformed);
            }
            else teamCopy(team, transformed, hamiltonian);
            work.step.apply(team, transformed, path.dense(team, effective), effective);

            // Propagate the lower coupling across the condensed block into the Schur complement for superblock - 1.
            const Columns adjoints{work.adjoints.array.data()}, images{work.images.array.data()},
                rates{work.rates.array.data()};
            if (has_above) work.cross.solveAdjoint(team, coupling.scale, coupling.matrix, adjoints);
            else teamCopy(team, adjoints, coupling.matrix);
            path.apply(team, adjoints, images);
            teamAssign(team, rates, adjoints - effective * images);
            if constexpr (Rho > 1 && Below == N)
                if (superblock == 1)
                {
                    teamCopy(team, work.forcing.tile(), images);
                    const SquareTile<Real, W> storage{work.assembled_adjoint.array.data()},
                        path_storage{work.assembled_path.array.data()};
                    if constexpr (P > N)
                        if (!has_above) teamIdentity(team, storage);
                    unitResponse(team, has_above ? work.cross.inverseAdjointTransposed(team, storage) : storage,
                                 path.dense(team, path_storage), effective, square_adjoints, work.response.tile());
                }
            teamReturnPath(team, tau_zeta * tau_zeta, effective, work.above.tile());
            teamAssign(team, hamiltonian_below,
                       blocks.template hamiltonian<Below>(team, superblock - 1, hamiltonian_below) -
                           transpose(images) * rates);
            work.cross.factor(team, tau_zeta, rates, square_images, square_adjoints);
            return hamiltonian_below;
        }

        // unitResponse forms the transposed forcing-to-rate map of (28) and (45) so per-residual solves read contiguous
        // rows.
        template <class Matrix, class Out, int W>
        SRE_HD static void unitResponse(const Team<W> &team, Matrix adjoint, Matrix path, Matrix effective,
                                        Matrix forward, Out transposed)
        {
            teamAssign(team, forward, adjoint * path);
            teamAssign(team, transposed, adjoint - forward * effective);
        }

        template <class Real, int W>
        SRE_HD static void closeMean(const Team<W> &team, Real tau, Real tau_zeta, PairTile<Real, W> mean,
                                     Work<Real, W> &work, HamiltonianView<N, Real, W> effective,
                                     TeamTile<Real, MeanColumns, Pair, W> transposed_maps)
        {
            const PairTile<Real, W> adjoints{work.adjoints.array.data()}, transformed{work.images.array.data()},
                slot{work.hamiltonian.array.data()}, path = work.above.tile();
            teamCloseReturnPath(team, tau, path);
            work.cross.solveAdjoint(team, Real(1), mean, adjoints);
            work.cross.solveAdjointRight(team, adjoints, transformed);
            const TeamTile<Real, Size, Pair, W> forced{work.rates.array.data()};
            if constexpr (Rho > 1)
            {
                // Unit forcing in superblock 1 enters the mean mode both through G_1 and through the neighbor term
                // tau_j ζ_1 in (28).
                const auto forcing = work.forcing.tile();
                teamAddScaledInPass(team, forcing.template rows<N>(0), tau_zeta, adjoints.template rows<N>(N));
                teamAddScaledInPass(team, forcing.template rows<N>(P), -tau_zeta, adjoints.template rows<N>(0));
                team.sync();
                teamAssign(team, forced, work.response.tile() * forcing);
            }
            if constexpr (P == N) work.step.apply(team, transformed, path, slot);
            else work.mean_step.apply(team, transformed, path, slot);
            const auto response = transposed_maps.template rows<Pair>(0);
            unitResponse(team, work.cross.inverseAdjointTransposed(team, transformed), path, slot, adjoints, response);
            teamCopyScaledInPass(team, effective.authority(), Real(-1), slot.quadrant(0, 0));
            teamCopyScaledInPass(team, effective.drift(), Real(-1), slot.quadrant(0, 1));
            teamCopyInPass(team, effective.curvature(), slot.quadrant(1, 1));
            team.sync();
            if constexpr (Rho > 1) mapForcing(team, forced, response, adjoints, transposed_maps);
        }

        // mapForcing reorders superblock 1's forcing response from [states; costates] blocks into per-mode pairs
        // for (47).
        template <class Real, class Response, int W>
        SRE_HD static void mapForcing(const Team<W> &team, TeamTile<Real, Size, Pair, W> forced, Response response,
                                      PairTile<Real, W> storage, TeamTile<Real, MeanColumns, Pair, W> transposed_maps)
        {
            if constexpr (P == N) teamAssign(team, transposed_maps.template rows<Pair>(Pair), forced * response);
            else
            {
                const TeamTile<Real, Size, Pair, W> maps{storage.entries};
                teamAssign(team, maps, forced * response);
                for (int slot = 0; slot < Geometry::Modes; ++slot)
                    for (int half = 0; half < 2; ++half)
                        teamCopyInPass(team, transposed_maps.template rows<N>((slot + 1) * Pair + half * N),
                                       maps.template rows<N>(half * P + slot * N));
                team.sync();
            }
        }
    };
} // namespace sre
