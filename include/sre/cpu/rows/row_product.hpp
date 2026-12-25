#pragma once

#include "sre/cpu/rows/row_tile.hpp"
#include "sre/cpu/rows/row_transpose.hpp"

#include <algorithm>

namespace sre::cpu
{
    inline constexpr int kLeftRows = 24, kStripRegisters = 3;

    // Transposed right operands transpose one output column strip at a time into contiguous SIMD registers.
    template <class Real, int K, int Columns, class Term>
    class StripTerm
    {
    public:
        explicit StripTerm(const Term &term) : term_{term.left, term.left_stride, term.right, term.right_stride, K}
        {
            if constexpr (Term::RightTransposed)
            {
                transposeRows<Columns, K, true>(term.right, term.right_stride, columns_, Stride);
                term_.right = columns_;
                term_.right_stride = Stride;
            }
        }
        StripTerm(const StripTerm &) = delete;
        const auto &term() const { return term_; }

    private:
        static constexpr int Stride = wholeRegisters<Real, Columns>();
        RowTerm<Real, Term::LeftTransposed, false, Term::Negative> term_;
        alignas(64) Real columns_[Term::RightTransposed ? K * Stride : 1];
    };

    // Transposed left operands larger than L1 pack kLeftRows rows at a time to avoid strided inner-loop cache misses.
    template <class Real, int R, int K, int Rows, class Term>
    class BlockTerm
    {
        static constexpr int kFirstCache = 32 * 1024;

    public:
        static constexpr bool Copies = Term::LeftTransposed && R * K * int(sizeof(Real)) > kFirstCache;

        explicit BlockTerm(const Term &term) : term_{term.left, term.left_stride, term.right, term.right_stride, K}
        {
            if constexpr (Copies)
            {
                transposeRows<K, Rows, true>(term.left, term.left_stride, rows_, Stride);
                term_.left = rows_;
                term_.left_stride = Stride;
            }
        }
        BlockTerm(const BlockTerm &) = delete;
        const auto &term() const { return term_; }

    private:
        static constexpr int Stride = wholeRegisters<Real, K>();
        RowTerm<Real, Term::LeftTransposed && !Copies, Term::RightTransposed, Term::Negative> term_;
        alignas(64) Real rows_[Copies ? Rows * Stride : 1];
    };

    template <class Real, int R, int C, bool Padded, int... K>
    class RowProduct
    {
    public:
        template <class... Terms>
        static void apply(Real *out, long out_stride, Real keep, const Terms &...terms)
        {
            if constexpr ((BlockTerm<Real, R, K, 1, Terms>::Copies || ...)) blocks<0>(out, out_stride, keep, terms...);
            else strips<0, R>(out, out_stride, keep, terms...);
        }

    private:
        template <int First, class... Terms>
        static void blocks(Real *out, long out_stride, Real keep, const Terms &...terms)
        {
            if constexpr (First < R)
            {
                constexpr int Rows = std::min(kLeftRows, R - First);
                [&](const auto &...block) { strips<0, Rows>(out, out_stride, keep, block.term()...); }(
                    BlockTerm<Real, R, K, Rows, Terms>(terms)...);
                blocks<First + Rows>(out + Rows * out_stride, out_stride, keep, terms.fromRow(Rows)...);
            }
        }

        template <int First, int Rows, class... Terms>
        static void strips(Real *out, long out_stride, Real keep, const Terms &...terms)
        {
            if constexpr (First < C)
            {
                constexpr int Size = RegisterLanes<Real>, Columns = std::min(kStripRegisters * Size, C - First);
                constexpr int Registers = (Columns + Size - 1) / Size, Held = Columns % Size;
                [&](const auto &...strip)
                {
                    multiplyStrip<Rows, Registers, Padded || Held == 0>(out + First, out_stride, keep, Held,
                                                                        strip.term()...);
                }(StripTerm<Real, K, Columns, Terms>(terms.fromColumn(First))...);
                strips<First + Columns, Rows>(out, out_stride, keep, terms...);
            }
        }
    };

    // SymmetricRowProduct computes only the upper triangle of a symmetric product sum, evaluating above-diagonal
    // strips in full row blocks and diagonal blocks one SIMD width tall.
    template <class Real, int N, int... K>
    class SymmetricRowProduct
    {
    public:
        template <class... Terms>
        static void apply(Real *out, long out_stride, Real keep, const Terms &...terms)
        {
            blocks<0>(out, out_stride, keep, terms...);
        }

    private:
        template <int First, class... Terms>
        static void blocks(Real *out, long out_stride, Real keep, const Terms &...terms)
        {
            if constexpr (First < N)
            {
                constexpr int Rows = std::min(kLeftRows, N - First), Right = N - First - Rows;
                [&](const auto &...block)
                {
                    if constexpr (Right > 0)
                        RowProduct<Real, Rows, Right, true, K...>::apply(out + Rows, out_stride, keep,
                                                                         block.term().fromColumn(Rows)...);
                    diagonal<Rows>(out, out_stride, keep, block.term()...);
                }(BlockTerm<Real, N, K, Rows, Terms>(terms)...);
                blocks<First + Rows>(out + Rows * (out_stride + 1), out_stride, keep,
                                     terms.fromRow(Rows).fromColumn(Rows)...);
            }
        }

        template <int Rows, class... Terms>
        static void diagonal(Real *out, long out_stride, Real keep, const Terms &...terms)
        {
            constexpr int Height = std::min(RegisterLanes<Real>, Rows);
            RowProduct<Real, Height, Rows, true, K...>::apply(out, out_stride, keep, terms...);
            if constexpr (Height < Rows)
                diagonal<Rows - Height>(out + Height * (out_stride + 1), out_stride, keep,
                                        terms.fromRow(Height).fromColumn(Height)...);
        }
    };

    template <int R, int K, class Real, bool LeftTransposed, bool Negative>
    void multiplyVector(const RowTerm<Real, LeftTransposed, false, Negative> &term, Real *out, Real keep)
    {
        if constexpr (LeftTransposed)
            RowProduct<Real, 1, R, false, K>::apply(
                out, R, keep, RowTerm<Real, false, false, Negative>{term.right, K, term.left, term.left_stride, K});
        else
        {
            constexpr int Size = RegisterLanes<Real>;
            for (int r = 0; r < R; ++r)
            {
                const Real *row = term.left + r * term.left_stride, *x = term.right;
                Lanes<Real> sum{};
                int k = 0;
                for (; k + Size <= K; k += Size) sum += loadLanes<Real>(row + k) * loadLanes<Real>(x + k);
                if constexpr (K % Size > 0)
                    sum += loadFirstLanes<Real>(row + k, K % Size) * loadFirstLanes<Real>(x + k, K % Size);
                Real total = sum[0];
                for (int lane = 1; lane < Size; ++lane) total += sum[lane];
                out[r] = (Negative ? -total : total) + (keep == Real(0) ? Real(0) : keep * out[r]);
            }
        }
    }
} // namespace sre::cpu
