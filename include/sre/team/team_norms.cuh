#pragma once

#include "sre/runtime/directed_rounding.hpp"
#include "sre/runtime/load_batches.hpp"
#include "sre/team/tile_entries.cuh"
#include "sre/team/tile_products.cuh"

namespace sre
{
    // Device arithmetic encodes directed rounding per instruction, whereas Team<kVectorThread> specializes
    // teamRoundUpward to bracket f in an upward-rounding MXCSR scope.
    template <class F, int W>
    SRE_DEVICE auto teamRoundUpward(const Team<W> &, F &&f)
    {
        return f();
    }

    template <int R, int C, int Stride, bool Padded, int W>
    SRE_DEVICE float teamFrobenius(const Team<W> &team, Tile<float, R, C, Stride, false, Padded> a)
    {
        float sum = 0.0f;
        team.forRange(0, R * C, [&](int e) { sum = __fmaf_ru(a[e], a[e], sum); });
        sum = team.reduce(sum, [](float x, float y) { return __fadd_ru(x, y); });
        team.sync();
        return __fsqrt_ru(sum);
    }

    template <class Matrix, int R, int C, int W>
    SRE_DEVICE void teamAssignUpward(const Team<W> &team, Tile<float, R, 1> out,
                                     TileProduct<Matrix, Tile<float, C, 1>> product)
    {
        team.template forEach<R>(
            [&](int r)
            {
                float sum = 0.0f;
                forBatches(C, [&](int c) { sum = __fmaf_ru(product.left(r, c), product.right[c], sum); });
                out[r] = sum;
            });
        team.sync();
    }

    template <int N, class F, int W>
    SRE_DEVICE float teamMaximum(const Team<W> &team, F &&f)
    {
        float largest = 0.0f;
        team.template forEach<N>([&](int e) { largest = fmaxf(largest, f(e)); });
        return team.reduce(largest, [](float a, float b) { return fmaxf(a, b); });
    }

    template <class Out, class Real, class In, int W>
    SRE_DEVICE void teamConvertScaledInPass(const Team<W> &team, Out out, Real scale, In in)
    {
        using Scalar = typename Out::Scalar;
        team.template forEach<Out::Count>(
            [&](int e)
            {
                if constexpr (std::is_same_v<Real, Scalar>) out[e] = scale * in[e];
                else out[e] = Scalar(double(scale * in[e]));
            });
    }

    template <int W>
    SRE_DEVICE float teamRoot(const Team<W> &, float x)
    {
        return sqrtf(x);
    }

    // Multi-lane GPU teams execute all kBalanceSweeps iterations unconditionally rather than synchronizing a warp-wide
    // convergence check each sweep.
    template <int N, int W>
    SRE_DEVICE constexpr bool teamConverged(const Team<W> &, Tile<float, N, 1>)
    {
        return false;
    }
} // namespace sre
