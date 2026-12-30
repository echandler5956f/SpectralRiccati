#pragma once

#include "sre/banded/superblock_terms.cuh"

namespace sre
{
    // Inside superblock K, G_K carries scalar tridiagonal integration shifts across adjacent slots and a dense return
    // block from above on top slot L alone. Exploiting that sparsity applies G_K without dense superblock products.
    template <int N, int Rho, int Depth, int Padding, class Real, int W>
    struct SuperblockReturnPath
    {
        using Geometry = SuperblockGeometry<N, Rho, Depth, Padding>;
        static constexpr int P = Geometry::Padded, L = Geometry::Last * N;
        // A superblock of one unpadded slot has no shifts, so its return path is the block from above.
        static constexpr bool Dense = P == N;

        LegendreOperators<Real, Rho, Depth> coefficients;
        int superblock;
        Real tau;
        bool has_above;
        HamiltonianView<N, const Real, W> above;
        HamiltonianView<P, Real, W> assembled;

        SRE_HD HamiltonianView<P, const Real, W> blocks() const
        {
            if constexpr (Dense)
                if (has_above) return above;
            return assembled;
        }
        SRE_HD void assemble(const Team<W> &team) const
        {
            if (Dense && has_above) return;
            teamZeroInPass(team, assembled.blocks);
            team.sync();
            forShifts(
                [&](int own, int below, Real weight)
                {
                    const auto echo = assembled.drift();
                    team.template forEach<N>(
                        [&](int i) { echo(below + i, own + i) = weight, echo(own + i, below + i) = -weight; });
                });
            team.sync();
            if (!has_above) return;
            for (int block = 0; block < 3; ++block)
                teamAddScaledInPass(team, assembled.blocks.template block<N, N>(block * P + L, L), Real(1),
                                    above.blocks.template rows<N>(block * N));
            team.sync();
        }

        // Aliasing y2 to the top half of out and y1 to the bottom half writes J G x directly without a post-swap.
        template <class In, class Out>
        SRE_HD void applySwapped(const Team<W> &team, In x, Out out) const
        {
            const auto x1 = x.template rows<P>(0), x2 = x.template rows<P>(P);
            const auto y1 = out.template rows<P>(P), y2 = out.template rows<P>(0);
            if (!Dense || !has_above)
            {
                teamZeroInPass(team, out);
                team.sync();
            }
            forShifts(
                [&](int own, int below, Real weight)
                {
                    auto shift = [&](Real scale, int from, int to)
                    {
                        teamAddScaledInPass(team, y1.template rows<N>(to), -scale, x1.template rows<N>(from));
                        teamAddScaledInPass(team, y2.template rows<N>(to), scale, x2.template rows<N>(from));
                        team.sync();
                    };
                    shift(weight, own, below);
                    shift(-weight, below, own);
                });
            if (!has_above) return;
            teamSwappedProductInPass(team, above, x1.template rows<N>(L), x2.template rows<N>(L),
                                     y1.template rows<N>(L), y2.template rows<N>(L), Real(Dense ? 0 : 1));
            team.sync();
        }

    private:
        template <class Visit>
        SRE_HD_PART void forShifts(Visit &&visit) const
        {
            Geometry::forHeldSlots(superblock,
                                   [&](int slot, int mode)
                                   {
                                       if (slot > 0)
                                           visit(slot * N, (slot - 1) * N, tau * coefficients.integrationWeight(mode));
                                   });
        }
    };
} // namespace sre
