#pragma once

#include "sre/banded/legendre_operators.hpp"
#include "sre/banded/superblock_geometry.hpp"
#include "sre/team/tile_entries.cuh"
#include "sre/team/tile_products.cuh"

namespace sre
{
    // Inside superblock K, J G_K carries scalar tridiagonal integration shifts tau_j ζ_m across adjacent slots and the
    // condensed return block from above on top slot L alone. Exploiting that sparsity applies J G_K without a dense
    // superblock product, and at Rho <= 2 it reduces directly to that single 2N x 2N block.
    template <int N, int Rho, int Depth, class Real, int W>
    struct SymmetricReturnPath
    {
        using Geometry = SuperblockGeometry<N, Rho, Depth>;
        static constexpr int P = Geometry::States, L = Geometry::Last * N, Pair = 2 * N;

        LegendreOperators<Real, Rho, Depth> operators;
        int superblock;
        Real tau;
        bool has_above;
        TeamTile<Real, Pair, Pair, W> above;

        template <class Columns>
        SRE_HD void apply(const Team<W> &team, Columns x, Columns out) const
        {
            if constexpr (P == N) return teamAssign(team, out, above * x);
            teamZeroInPass(team, out);
            team.sync();
            for (int slot = 1; slot < Geometry::Modes; ++slot)
            {
                if (!Geometry::holds(superblock, slot)) continue;
                const Real tau_zeta = tau * operators.integrationWeight(Geometry::mode(superblock, slot));
                shift(team, tau_zeta, x, slot * N, out, (slot - 1) * N);
                shift(team, -tau_zeta, x, (slot - 1) * N, out, slot * N);
            }
            if (!has_above) return;
            const auto states = x.template rows<N>(L), costates = x.template rows<N>(P + L);
            teamAddInPass(team, out.template rows<N>(L),
                          above.quadrant(0, 0) * states + above.quadrant(0, 1) * costates);
            teamAddInPass(team, out.template rows<N>(P + L),
                          above.quadrant(1, 0) * states + above.quadrant(1, 1) * costates);
            team.sync();
        }

        template <class Square>
        SRE_HD Square dense(const Team<W> &team, Square storage) const
        {
            if constexpr (P == N) return above;
            else
            {
                teamZeroInPass(team, storage);
                team.sync();
                for (int slot = 1; slot < Geometry::Modes; ++slot)
                {
                    if (!Geometry::holds(superblock, slot)) continue;
                    const Real tau_zeta = tau * operators.integrationWeight(Geometry::mode(superblock, slot));
                    const int own = slot * N, below = own - N;
                    team.template forEach<N>(
                        [&](int i)
                        {
                            storage(below + i, P + own + i) = storage(P + own + i, below + i) = tau_zeta;
                            storage(own + i, P + below + i) = storage(P + below + i, own + i) = -tau_zeta;
                        });
                }
                team.sync();
                if (!has_above) return storage;
                for (int half = 0; half < 4; ++half)
                    teamAddScaledInPass(team, storage.template block<N, N>(half / 2 * P + L, half % 2 * P + L), Real(1),
                                        above.quadrant(half / 2, half % 2));
                team.sync();
                return storage;
            }
        }

    private:
        template <class Columns>
        SRE_HD static void shift(const Team<W> &team, Real tau_zeta, Columns x, int from, Columns out, int to)
        {
            teamAddScaledInPass(team, out.template rows<N>(to), tau_zeta, x.template rows<N>(P + from));
            teamAddScaledInPass(team, out.template rows<N>(P + to), -tau_zeta, x.template rows<N>(from));
            team.sync();
        }
    };
} // namespace sre
