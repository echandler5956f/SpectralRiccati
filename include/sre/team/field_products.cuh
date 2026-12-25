#pragma once

#include "sre/linalg/field.hpp"
#include "sre/linalg/packed.hpp"
#include "sre/team/tile_products.cuh"

namespace sre
{
    // FieldMatrix and SymmetricFieldMatrix evaluate matrix-vector products directly from strided or packed field
    // storage without unpacking a dense tile.
    template <class Item, int R, int C, bool Transposed = false>
    struct FieldMatrix
    {
        Item item;
        SRE_HD_PART auto operator()(int r, int c) const { return item[Transposed ? c * R + r : r * C + c]; }
    };
    template <class Item, int N>
    struct SymmetricFieldMatrix
    {
        Item item;
        SRE_HD_PART auto operator()(int r, int c) const { return item[packedIndex<N>(r, c)]; }
    };

    template <int R, int C, class T, int Entries, class Stride>
    SRE_HD_PART auto fieldMatrix(FieldItem<T, Entries, Stride> item)
    {
        if constexpr (Entries != R * C) return SymmetricFieldMatrix<FieldItem<T, Entries, Stride>, R>{item};
        else if constexpr (std::is_same_v<Stride, Adjacent>) return Tile<T, R, C>{item.first};
        else return FieldMatrix<FieldItem<T, Entries, Stride>, R, C>{item};
    }
    template <class Item, int R, int C>
    SRE_HD_PART FieldMatrix<Item, C, R, true> transpose(FieldMatrix<Item, R, C> a)
    {
        return {a.item};
    }

    template <bool Transposed, class Matrix>
    SRE_HD_PART auto transposeIf(Matrix a)
    {
        if constexpr (Transposed) return transpose(a);
        else return a;
    }

    template <class Item, int R, int C, bool Transposed, class In>
    SRE_HD_PART TileProduct<FieldMatrix<Item, R, C, Transposed>, Tile<In, C, 1>>
    operator*(FieldMatrix<Item, R, C, Transposed> a, Tile<In, C, 1> x)
    {
        return {a, x};
    }
    template <class Item, int N, class In>
    SRE_HD_PART TileProduct<SymmetricFieldMatrix<Item, N>, Tile<In, N, 1>> operator*(SymmetricFieldMatrix<Item, N> a,
                                                                                     Tile<In, N, 1> x)
    {
        return {a, x};
    }

    template <class Real, int R, int C, class Matrix, class In, bool Negative, int W>
    SRE_HD_PART void teamAccumulateVectorInPass(const Team<W> &team, Tile<Real, R, 1> out,
                                                TileProduct<Matrix, Tile<In, C, 1>, Negative> product, Real keep)
    {
        team.template forEach<R>(
            [&](int r)
            {
                Real sum = keep == Real(0) ? Real(0) : keep * out[r];
#pragma unroll
                for (int c = 0; c < C; ++c)
                {
                    const Real term = product.left(r, c) * product.right[c];
                    sum += Negative ? -term : term;
                }
                out[r] = sum;
            });
    }
    template <class Real, int R, int C, class Item, bool Transposed, class In, bool Negative, int W>
    SRE_HD_PART void
    teamAccumulateInPass(const Team<W> &team, Tile<Real, R, 1> out,
                         TileProduct<FieldMatrix<Item, R, C, Transposed>, Tile<In, C, 1>, Negative> product,
                         std::type_identity_t<Real> keep)
    {
        teamAccumulateVectorInPass(team, out, product, keep);
    }
    template <class Real, int N, class Item, class In, bool Negative, int W>
    SRE_HD_PART void teamAccumulateInPass(const Team<W> &team, Tile<Real, N, 1> out,
                                          TileProduct<SymmetricFieldMatrix<Item, N>, Tile<In, N, 1>, Negative> product,
                                          std::type_identity_t<Real> keep)
    {
        teamAccumulateVectorInPass(team, out, product, keep);
    }
} // namespace sre
