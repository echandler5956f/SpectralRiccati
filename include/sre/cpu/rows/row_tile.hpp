#pragma once

#include "sre/cpu/rows/lanes.hpp"

namespace sre::cpu
{
    template <class Real, bool LeftTransposed_, bool RightTransposed_, bool Negative_>
    struct RowTerm
    {
        static constexpr bool LeftTransposed = LeftTransposed_, RightTransposed = RightTransposed_,
                              Negative = Negative_;
        const Real *left;
        long left_stride;
        const Real *right;
        long right_stride;
        int inner;

        RowTerm fromRow(int r) const
        {
            return {left + (LeftTransposed ? r : r * left_stride), left_stride, right, right_stride, inner};
        }
        RowTerm fromColumn(int c) const
        {
            return {left, left_stride, right + (RightTransposed ? c * right_stride : c), right_stride, inner};
        }
    };

    // RowTile fuses variadic matrix-product terms in an unrolled Rows x Registers SIMD accumulator tile sized to hide
    // FMA pipeline latency.
    template <class Real, int Rows, int Registers, bool Whole>
    struct RowTile
    {
        static constexpr int Size = RegisterLanes<Real>;
        using Vector = Lanes<Real>;

        template <class... Terms>
        SRE_LANES static void apply(Real *out, long out_stride, Real keep, int held, const Terms &...terms)
        {
            Vector sum[Rows][Registers] = {};
            (accumulate(sum, held, terms), ...);
#pragma GCC unroll 12
            for (int r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                for (int v = 0; v < Registers; ++v)
                {
                    Real *to = out + r * out_stride;
                    store(to, v, keep == Real(0) ? sum[r][v] : sum[r][v] + keep * load(to, v, held), held);
                }
        }

    private:
        template <class Term>
        SRE_LANES static void accumulate(Vector (&sum)[Rows][Registers], int held, const Term &term)
        {
            const Real *left = term.left, *right = term.right, *left_rows[Rows];
#pragma GCC unroll 12
            for (int r = 0; r < Rows; ++r) left_rows[r] = left + r * term.left_stride;
            for (int k = 0; k < term.inner; ++k, left += term.left_stride, right += term.right_stride)
            {
                Vector row[Registers];
#pragma GCC unroll 4
                for (int v = 0; v < Registers; ++v) row[v] = load(right, v, held);
#pragma GCC unroll 12
                for (int r = 0; r < Rows; ++r)
                {
                    const Real x = Term::LeftTransposed ? left[r] : left_rows[r][k];
#pragma GCC unroll 4
                    for (int v = 0; v < Registers; ++v)
                        if constexpr (Term::Negative) sum[r][v] -= x * row[v];
                        else sum[r][v] += x * row[v];
                }
            }
        }
        SRE_LANES static Vector load(const Real *row, int v, int held)
        {
            if (Whole || v + 1 < Registers) return loadLanes<Real>(row + v * Size);
            return loadFirstLanes<Real>(row + v * Size, held);
        }
        SRE_LANES static void store(Real *row, int v, const Vector &lanes, int held)
        {
            if (Whole || v + 1 < Registers) storeLanes<Real>(row + v * Size, lanes);
            else storeFirstLanes<Real>(row + v * Size, lanes, held);
        }
    };

    // Tile heights differ by at most one row across the strip so a short remainder never exposes FMA latency.
    template <int R, int Registers, bool Whole, class Real, class... Terms>
    SRE_LANES void multiplyStrip(Real *out, long out_stride, Real keep, int held, const Terms &...terms)
    {
        constexpr int Accumulators = 12, Tallest = Accumulators / Registers;
        constexpr int Tiles = (R + Tallest - 1) / Tallest, Height = (R + Tiles - 1) / Tiles;
        constexpr int Tall = R - Tiles * (Height - 1);
        int r = 0;
        for (; r < Tall * Height; r += Height)
            RowTile<Real, Height, Registers, Whole>::apply(out + r * out_stride, out_stride, keep, held,
                                                           terms.fromRow(r)...);
        if constexpr (Tall < Tiles)
            for (; r < R; r += Height - 1)
                RowTile<Real, Height - 1, Registers, Whole>::apply(out + r * out_stride, out_stride, keep, held,
                                                                   terms.fromRow(r)...);
    }
} // namespace sre::cpu
