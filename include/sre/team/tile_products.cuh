#pragma once

#include "sre/team/team_linalg.cuh"
#include "sre/team/tile.cuh"
#include "sre/team/tile_entries.cuh"

#include <type_traits>

namespace sre
{
    template <class Left, class Right, bool Negative = false>
    struct TileProduct
    {
        Left left;
        Right right;
        SRE_HD_PART TileProduct<Left, Right, !Negative> operator-() const { return {left, right}; }
    };

    template <IsTile Left, IsTile Right>
        requires(Left::Cols == Right::Rows)
    SRE_HD_PART TileProduct<Left, Right> operator*(Left a, Right b)
    {
        return {a, b};
    }

    // ProductSum pairs two compatible matrix products so Team<kVectorThread> can fuse both into a single
    // register-accumulator pass.
    template <class First, class Second>
    struct ProductSum
    {
        First first;
        Second second;
        SRE_HD_PART auto operator-() const { return ProductSum<decltype(-first), decltype(-second)>{-first, -second}; }
    };
    template <class A, class B, bool NegativeA, class C, class D, bool NegativeB>
    SRE_HD_PART ProductSum<TileProduct<A, B, NegativeA>, TileProduct<C, D, NegativeB>>
    operator+(TileProduct<A, B, NegativeA> x, TileProduct<C, D, NegativeB> y)
    {
        return {x, y};
    }
    template <class A, class B, bool NegativeA, class C, class D, bool NegativeB>
    SRE_HD_PART auto operator-(TileProduct<A, B, NegativeA> x, TileProduct<C, D, NegativeB> y)
    {
        return x + -y;
    }

    template <class Real, int R, int C, int Stride, bool Padded, IsTile Left, IsTile Right, bool Negative, int W>
    SRE_HD_PART void teamAccumulateInPass(const Team<W> &team, Tile<Real, R, C, Stride, false, Padded> out,
                                          TileProduct<Left, Right, Negative> product, std::type_identity_t<Real> keep)
    {
        static_assert(Left::Rows == R && Right::Cols == C, "the product has the shape of its target");
        teamMultiplyInPass<R, Left::Cols, C, Left::kTransposed, Right::kTransposed, Left::kStride, Right::kStride,
                           Stride>(team, product.left.entries, product.right.entries, out.entries,
                                   Real(Negative ? -1 : 1), keep);
    }
    template <class Real, int R, int C, int Stride, bool Padded, class First, class Second, int W>
    SRE_HD_PART void teamAccumulateInPass(const Team<W> &team, Tile<Real, R, C, Stride, false, Padded> out,
                                          ProductSum<First, Second> sum, std::type_identity_t<Real> keep)
    {
        teamAccumulateInPass(team, out, sum.first, keep);
        teamAccumulateInPass(team, out, sum.second, Real(1));
    }
    template <class Real, int N, int Stride, bool Padded, class Product, int W>
    SRE_HD_PART void teamAccumulateInPass(const Team<W> &team, SymmetricTile<Real, N, Stride, Padded> out,
                                          Product product, std::type_identity_t<Real> keep)
    {
        teamAccumulateInPass(team, out.tile, product, keep);
    }

    template <class Real, class Product>
    struct ScaledProduct
    {
        Real scale;
        Product product;
    };
    template <class Real, class Left, class Right, bool Negative>
    SRE_HD_PART ScaledProduct<Real, TileProduct<Left, Right, Negative>>
    operator*(Real scale, TileProduct<Left, Right, Negative> product)
    {
        return {scale, product};
    }

    template <class Base, class Product>
    struct BasedProduct
    {
        Base base;
        Product product;
    };
    template <class Real, int R, int C, int Stride, bool Padded, class Left, class Right, bool Negative>
    SRE_HD_PART auto operator+(Tile<Real, R, C, Stride, false, Padded> base, TileProduct<Left, Right, Negative> product)
    {
        return BasedProduct<decltype(base), decltype(product)>{base, product};
    }
    template <class Real, int R, int C, int Stride, bool Padded, class Left, class Right, bool Negative>
    SRE_HD_PART auto operator-(Tile<Real, R, C, Stride, false, Padded> base, TileProduct<Left, Right, Negative> product)
    {
        return base + -product;
    }

    template <class Out>
    struct TileEntry;
    template <class Real, int R, int C, int Stride, bool Padded>
    struct TileEntry<Tile<Real, R, C, Stride, false, Padded>>
    {
        using Type = Real;
    };
    template <class Real, int N, int Stride, bool Padded>
    struct TileEntry<SymmetricTile<Real, N, Stride, Padded>>
    {
        using Type = Real;
    };

    template <class Out, class Product, int W>
    SRE_HD_PART void teamAssignInPass(const Team<W> &team, Out out, Product product)
    {
        teamAccumulateInPass(team, out, product, typename TileEntry<Out>::Type(0));
    }
    template <class Out, class Product, int W>
    SRE_HD_PART void teamAddInPass(const Team<W> &team, Out out, Product product)
    {
        teamAccumulateInPass(team, out, product, typename TileEntry<Out>::Type(1));
    }
    template <class Out, class Product, int W>
    SRE_HD_PART void teamSubtractInPass(const Team<W> &team, Out out, Product product)
    {
        teamAccumulateInPass(team, out, -product, typename TileEntry<Out>::Type(1));
    }

    template <class Out, class Product, int W>
    SRE_HD_PART void teamAssign(const Team<W> &team, Out out, Product product)
    {
        teamAssignInPass(team, out, product);
        team.sync();
    }
    template <class Real, int R, int C, int Stride, bool Padded, class Left, class Right, bool Negative, int W>
    SRE_HD_PART void teamAssign(const Team<W> &team, Tile<Real, R, C, Stride, false, Padded> out,
                                ScaledProduct<Real, TileProduct<Left, Right, Negative>> scaled)
    {
        if constexpr (W == kVectorThread)
        {
            teamAssign(team, out, scaled.product);
            teamForEntries(team, [&](auto &x) { x *= scaled.scale; }, out);
        }
        else
            teamMultiply<R, Left::Cols, C, Left::kTransposed, Right::kTransposed, Left::kStride, Right::kStride,
                         Stride>(team, scaled.product.left.entries, scaled.product.right.entries, out.entries,
                                 Negative ? -scaled.scale : scaled.scale);
    }
    template <class Real, int R, int C, int Stride, bool Padded, class Base, class Left, class Right, bool Negative,
              int W>
    SRE_HD_PART void teamAssign(const Team<W> &team, Tile<Real, R, C, Stride, false, Padded> out,
                                BasedProduct<Base, TileProduct<Left, Right, Negative>> sum)
    {
        if constexpr (Team<W>::Block)
        {
            blockMultiply<R, Left::Cols, C, Left::kTransposed, Right::kTransposed, Left::kStride, Right::kStride,
                          Stride, Base::kStride>(team, sum.product.left.entries, sum.product.right.entries, out.entries,
                                                 Real(Negative ? -1 : 1), sum.base.entries, Real(1));
            team.sync();
        }
        else
        {
            if (out.entries != sum.base.entries) teamCopy(team, out, sum.base);
            teamAdd(team, out, sum.product);
        }
    }
    template <class Out, class Product, int W>
    SRE_HD_PART void teamAdd(const Team<W> &team, Out out, Product product)
    {
        teamAddInPass(team, out, product);
        team.sync();
    }
    template <class Out, class Product, int W>
    SRE_HD_PART void teamSubtract(const Team<W> &team, Out out, Product product)
    {
        teamSubtractInPass(team, out, product);
        team.sync();
    }
} // namespace sre
