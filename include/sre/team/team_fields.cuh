#pragma once

#include "sre/linalg/field.hpp"
#include "sre/linalg/packed.hpp"
#include "sre/team/tile.cuh"

namespace sre
{
    template <class Item, class Out, int W>
    SRE_HD void teamLoadDense(const Team<W> &team, Item item, Out out)
    {
        team.template forEachStaged<Out::Count>([&](int e) { return item[e]; },
                                                [&](int e, auto x) { out[e] = typename Out::Scalar(x); });
        team.sync();
    }
    template <class In, class Item, int W>
    SRE_HD void teamStoreDense(const Team<W> &team, In in, Item item)
    {
        team.template forEachStaged<In::Count>([&](int e) { return typename Item::Scalar(in[e]); },
                                               [&](int e, auto x) { item[e] = x; });
        team.sync();
    }
    template <class Item, class Out, int W>
    SRE_HD void teamLoadSymmetric(const Team<W> &team, Item item, Out out)
    {
        constexpr int N = Out::Rows;
        team.template forEachStaged<N * N>([&](int e) { return item[packedIndex<N>(e / N, e % N)]; },
                                           [&](int e, auto x) { out[e] = typename Out::Scalar(x); });
        team.sync();
    }
    template <class In, class Item, int W>
    SRE_HD void teamStoreSymmetric(const Team<W> &team, In in, Item item)
    {
        constexpr int N = In::Rows;
        using Real = typename In::Scalar;
        team.template forEach<N * N>(
            [&](int e)
            {
                const int r = e / N, c = e % N;
                if (c < r) return;
                item[packedIndex<N>(r, c)] = typename Item::Scalar(Real(0.5) * (in(r, c) + in(c, r)));
            });
        team.sync();
    }

    template <class Item, class Out, int W>
    SRE_HD_PART void teamLoad(const Team<W> &team, Item item, Out out)
    {
        if constexpr (Item::Entries == Out::Count) return teamLoadDense(team, item, out);
        else
        {
            static_assert(Item::Entries == TriangleSize<Out::Rows>, "the field stores matrices of the tile's shape");
            teamLoadSymmetric(team, item, out);
        }
    }
    template <class In, class Item, int W>
    SRE_HD_PART void teamStore(const Team<W> &team, In in, Item item)
    {
        if constexpr (Item::Entries == In::Count) return teamStoreDense(team, in, item);
        else
        {
            static_assert(Item::Entries == TriangleSize<In::Rows>, "the field stores matrices of the tile's shape");
            teamStoreSymmetric(team, in, item);
        }
    }

    template <class Item, class Real, int W>
    SRE_HD_PART void teamLoad(const Team<W> &team, Item item, Real *out)
    {
        teamLoadDense(team, item, Tile<Real, Item::Entries, 1>{out});
    }
    template <class Item, class Real, int W>
    SRE_HD_PART void teamStore(const Team<W> &team, Real *in, Item item)
    {
        teamStoreDense(team, Tile<Real, Item::Entries, 1>{in}, item);
    }
} // namespace sre
