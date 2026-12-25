#pragma once

#include "sre/runtime/host_device.hpp"
#include "sre/team/row_stride.hpp"
#include "sre/team/team.cuh"

#include <type_traits>

namespace sre
{
    // A Tile carries the shape, stride, and orientation of a matrix in its type, so a product of mismatched operands
    // does not compile. Forced inlining reduces each product to the same instructions as a direct teamMultiply call.
    // When Padded is true, vector loads and stores may access the padding lanes between column C and Stride.
    template <class Real, int R, int C, int Stride = C, bool Transposed = false, bool Padded = false>
    struct Tile
    {
        using Scalar = std::remove_const_t<Real>;
        static constexpr int Rows = R, Cols = C, Count = R * C, kStride = Stride;
        static constexpr bool kTransposed = Transposed, kContiguous = Stride == C && !Transposed;
        Real *entries;

        SRE_HD_PART operator Tile<const Real, R, C, Stride, Transposed, Padded>() const
            requires(!std::is_const_v<Real>)
        {
            return {entries};
        }
        SRE_HD_PART Real &operator()(int r, int c) const
        {
            return Transposed ? entries[c * Stride + r] : entries[r * Stride + c];
        }
        SRE_HD_PART Real &operator[](int e) const
        {
            if constexpr (kContiguous) return entries[e];
            else return (*this)(e / C, e % C);
        }
        template <int BlockRows, int BlockCols>
        SRE_HD_PART Tile<Real, BlockRows, BlockCols, Stride, false, Padded && BlockCols == C> block(int row,
                                                                                                    int col) const
        {
            static_assert(!Transposed, "take the block first, then transpose it");
            return {entries + row * Stride + col};
        }
        template <int BlockRows>
        SRE_HD_PART Tile<Real, BlockRows, C, Stride, false, Padded> rows(int row) const
        {
            return block<BlockRows, C>(row, 0);
        }
        SRE_HD_PART Tile<Real, R / 2, C / 2, Stride> quadrant(int row, int col) const
        {
            static_assert(R % 2 == 0 && C % 2 == 0, "only even dimensions split into quadrants");
            return block<R / 2, C / 2>(row * (R / 2), col * (C / 2));
        }
    };

    template <class Real, int R, int C, int Stride, bool Transposed, bool Padded>
    SRE_HD_PART Tile<Real, C, R, Stride, !Transposed, Padded> transpose(Tile<Real, R, C, Stride, Transposed, Padded> a)
    {
        return {a.entries};
    }

    template <class Matrix>
    concept IsTile = requires { Matrix::kTransposed; };

    template <int Rows, class Real, int C>
    SRE_HD_PART Tile<const Real, Rows, C, 0> repeatedRow(Tile<Real, C, 1> x)
    {
        return {x.entries};
    }
    template <int Cols, class Real, int R>
    SRE_HD_PART Tile<const Real, R, Cols, 0, true> repeatedColumn(Tile<Real, R, 1> x)
    {
        return {x.entries};
    }

    template <class Real, int N, int Stride, bool Padded>
    struct SymmetricTile
    {
        Tile<Real, N, N, Stride, false, Padded> tile;
    };
    template <class Real, int N, int Stride, bool Padded>
    SRE_HD_PART SymmetricTile<Real, N, Stride, Padded> symmetric(Tile<Real, N, N, Stride, false, Padded> a)
    {
        return {a};
    }

    template <class Real, int R, int C, int W>
    using TeamTile = Tile<Real, R, C, rowStride<Real, C, W>(), false, W == kVectorThread && (C > 1)>;

    template <class Real, int R, int C, int W>
    struct TeamMatrix
    {
        TeamArray<Real, R * rowStride<Real, C, W>(), W> array;

        SRE_HD explicit TeamMatrix(TeamArena<W> &arena) : array(arena) {}
        SRE_HD TeamTile<Real, R, C, W> tile() { return {array.data()}; }
    };
} // namespace sre
