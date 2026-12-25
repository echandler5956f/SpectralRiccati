#pragma once

#include "sre/cpu/rows/row_entries.hpp"
#include "sre/cpu/rows/row_inverse.hpp"
#include "sre/cpu/rows/row_product.hpp"
#include "sre/cpu/rows/row_transpose.hpp"
#include "sre/team/tile_entries.cuh"
#include "sre/team/tile_products.cuh"

#include <type_traits>

namespace sre
{
    // Specializations of the Team algebra primitives for Team<kVectorThread> dispatch tile products and inversions to
    // AVX2 row kernels, where padded tiles may be read up to one SIMD register past their final entry.
    namespace cpu
    {
        template <class Left, class Right, bool Negative>
        RowTerm<typename Left::Scalar, Left::kTransposed, Right::kTransposed, Negative>
        rowTerm(const TileProduct<Left, Right, Negative> &product)
        {
            return {product.left.entries, Left::kStride, product.right.entries, Right::kStride, Left::Cols};
        }
        template <class Product>
        inline constexpr int InnerSize = decltype(Product::left)::Cols;
    } // namespace cpu

    template <class Real, int R, int C, int Stride, bool Padded, IsTile Left, IsTile Right, bool Negative>
    void teamAccumulateInPass(const Team<kVectorThread> &, Tile<Real, R, C, Stride, false, Padded> out,
                              TileProduct<Left, Right, Negative> product, std::type_identity_t<Real> keep)
    {
        static_assert(Left::Rows == R && Right::Cols == C, "the product has the shape of its target");
        if constexpr (C == 1 && Stride == C && Right::kContiguous)
            cpu::multiplyVector<R, Left::Cols>(cpu::rowTerm(product), out.entries, keep);
        else cpu::RowProduct<Real, R, C, Padded, Left::Cols>::apply(out.entries, Stride, keep, cpu::rowTerm(product));
    }
    template <class Real, int R, int C, int Stride, bool Padded, class First, class Second>
    void teamAccumulateInPass(const Team<kVectorThread> &, Tile<Real, R, C, Stride, false, Padded> out,
                              ProductSum<First, Second> sum, std::type_identity_t<Real> keep)
    {
        cpu::RowProduct<Real, R, C, Padded, cpu::InnerSize<First>, cpu::InnerSize<Second>>::apply(
            out.entries, Stride, keep, cpu::rowTerm(sum.first), cpu::rowTerm(sum.second));
    }

    template <int R, int K, int C, bool TransposeA = false, bool TransposeB = false, int StrideA = TransposeA ? R : K,
              int StrideB = TransposeB ? K : C, int StrideOut = C, class Real>
    void teamMultiplyInPass(const Team<kVectorThread> &team, const Real *a, const Real *b, Real *out,
                            Real alpha = Real(1), Real beta = Real(0))
    {
        const Tile<const Real, R, K, StrideA, TransposeA> left{a};
        const Tile<const Real, K, C, StrideB, TransposeB> right{b};
        const Tile<Real, R, C, StrideOut> target{out};
        if (alpha == Real(1)) return teamAccumulateInPass(team, target, left * right, beta);
        Real entries[R * C];
        const Tile<Real, R, C> product{entries};
        teamAccumulateInPass(team, product, left * right, Real(0));
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c)
                target(r, c) = alpha * product(r, c) + (beta == Real(0) ? Real(0) : beta * target(r, c));
    }

    template <class Real, int N, int Stride, class A, class B, bool Negative>
    void teamAccumulateInPass(const Team<kVectorThread> &, SymmetricTile<Real, N, Stride, true> out,
                              TileProduct<A, B, Negative> product, std::type_identity_t<Real> keep)
    {
        cpu::SymmetricRowProduct<Real, N, A::Cols>::apply(out.tile.entries, Stride, keep, cpu::rowTerm(product));
    }
    template <class Real, int N, int Stride, class First, class Second>
    void teamAccumulateInPass(const Team<kVectorThread> &, SymmetricTile<Real, N, Stride, true> out,
                              ProductSum<First, Second> sum, std::type_identity_t<Real> keep)
    {
        cpu::SymmetricRowProduct<Real, N, cpu::InnerSize<First>, cpu::InnerSize<Second>>::apply(
            out.tile.entries, Stride, keep, cpu::rowTerm(sum.first), cpu::rowTerm(sum.second));
    }
    template <class Real, int N, int Stride>
    void teamSymmetrize(const Team<kVectorThread> &, Tile<Real, N, N, Stride, false, true> a)
    {
        cpu::mirrorUpperRows<N>(a.entries, Stride);
    }
    template <class Real, int N, int Stride>
    void teamSymmetrizePair(const Team<kVectorThread> &team, Tile<Real, N, N, Stride, false, true> a,
                            Tile<Real, N, N, Stride, false, true> b)
    {
        teamSymmetrize(team, a);
        teamSymmetrize(team, b);
    }

    template <class Real, int N, int Stride>
    void teamInverse(const Team<kVectorThread> &, Tile<Real, N, N, Stride, false, true> a)
    {
        cpu::RowInverse<Real, N, Stride>::apply(a.entries);
    }

    template <class Real, int N, int Stride, bool Padded>
    void teamIdentity(const Team<kVectorThread> &team, Tile<Real, N, N, Stride, false, Padded> out)
    {
        teamZeroInPass(team, out);
        teamShiftDiagonalInPass(team, out, Real(1));
    }

    template <class F, class Real, int R, int C, int Stride, bool Transposed, bool Padded, class... Tiles>
    void teamForEntriesInPass(const Team<kVectorThread> &, F &&f, Tile<Real, R, C, Stride, Transposed, Padded> first,
                              Tiles... others)
    {
        if constexpr (C == 1 && decltype(first)::kContiguous && (Tiles::kContiguous && ...))
            cpu::RowEntries<R, false, cpu::TileRows<Tiles>::kPadded...>::apply(f, first.entries, others.entries...);
        else
            [&](const auto &...matrices)
            {
                for (int r = 0; r < R; ++r)
                    cpu::RowEntries<C, std::remove_cvref_t<decltype(matrices)>::kPadded...>::apply(f,
                                                                                                   matrices.row(r)...);
            }(cpu::TileRows(first), cpu::TileRows(others)...);
    }
} // namespace sre
