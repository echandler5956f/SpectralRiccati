#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/team/team_block_strips.cuh"

#include <type_traits>
#include <utility>

namespace sre
{
#ifdef __CUDA_ARCH__
    // Packing the top 23 magnitude bits above the 8-bit row complement 255 - r lets one unsigned __reduce_max_sync
    // select the largest pivot and break ties toward the first row.
    inline constexpr int kPivotRowBits = 8;
    inline constexpr unsigned kPivotRowMask = (1u << kPivotRowBits) - 1, kMagnitudeMask = 0x7fffffffu & ~kPivotRowMask;
    __device__ inline unsigned leadingBits(float x) { return __float_as_uint(x); }
    __device__ inline unsigned leadingBits(double x) { return unsigned(__double2hiint(x)); }
    __device__ inline unsigned leadingBits(DoubleFloat x) { return __float_as_uint(x.hi); }
    __device__ inline int pivotRow(unsigned key) { return int(kPivotRowMask - (key & kPivotRowMask)); }

    template <int Count, class F>
    __device__ void forIndices(F &&f)
    {
        [&]<int... I>(std::integer_sequence<int, I...>)
        { (f(std::integral_constant<int, I>()), ...); }(std::make_integer_sequence<int, Count>());
    }

    // Updating lookahead column kk + 1 first overlaps the next warp-wide pivot reduction and reciprocal with the
    // remaining in-panel column updates.
    template <int N, class Real, int W, int Slots, int Width>
    __device__ void factorPanel(int lane, int j, Real (&v)[Slots][Width], const StripScratch<N, Real, W> &scratch,
                                Real *panel)
    {
        using Scratch = StripScratch<N, Real, W>;
        const Team<kWarpLanes> warp{lane};
        unsigned live[Slots], rank[Slots];
#pragma unroll
        for (int i = 0; i < Slots; ++i)
        {
            const int r = i * kWarpLanes + lane;
            const bool unused = r < N && scratch.steps[r] == kUnpivoted;
            live[i] = unused ? kMagnitudeMask : 0u;
            rank[i] = unused ? kPivotRowMask - unsigned(r) : 0u;
        }
        unsigned top;
        int best;
        auto search = [&](auto column)
        {
            unsigned key = 0;
#pragma unroll
            for (int i = 0; i < Slots; ++i) key = max(key, (leadingBits(v[i][column]) & live[i]) | rank[i]);
            best = pivotRow(key) / kWarpLanes;
            top = warpMax(warp.mask, key);
        };
        Real candidate[Width], candidate_inverse;
        auto ready = [&](auto column)
        {
#pragma unroll
            for (int c = 0; c < Width; ++c)
            {
                candidate[c] = v[0][c];
#pragma unroll
                for (int i = 1; i < Slots; ++i) candidate[c] = i == best ? v[i][c] : candidate[c];
            }
            candidate_inverse = reciprocal(candidate[column]);
        };
        search(std::integral_constant<int, 0>());
        ready(std::integral_constant<int, 0>());
        forIndices<Width>(
            [&](auto column)
            {
                constexpr int kk = column, next = kk + 1;
                const int p = pivotRow(top), owner = p % kWarpLanes;
                const Real inverse = teamShuffle(warp, candidate_inverse, owner);
                Real pivot_row[Width], g[Slots];
#pragma unroll
                for (int c = 0; c < Width; ++c)
                    if (c != kk) pivot_row[c] = teamShuffle(warp, candidate[c], owner);
#pragma unroll
                for (int i = 0; i < Slots; ++i)
                {
                    const bool pivot = i * kWarpLanes + lane == p;
                    g[i] = pivot ? Real(0) : v[i][kk] * inverse;
                    v[i][kk] = pivot ? Real(1) : -g[i];
                    live[i] = pivot ? 0u : live[i];
                    rank[i] = pivot ? 0u : rank[i];
                }
                if constexpr (next < Width)
                {
#pragma unroll
                    for (int i = 0; i < Slots; ++i) v[i][next] = multiplyAdd(-g[i], pivot_row[next], v[i][next]);
                    search(std::integral_constant<int, next>());
                }
#pragma unroll
                for (int i = 0; i < Slots; ++i)
#pragma unroll
                    for (int c = 0; c < Width; ++c)
                        if (c != kk && c != next) v[i][c] = multiplyAdd(-g[i], pivot_row[c], v[i][c]);
                if (lane == 0)
                    scratch.pivots[j * Width + kk] = p, scratch.steps[p] = j * Width + kk,
                                               scratch.inverses[kk] = inverse;
                if constexpr (next < Width) ready(std::integral_constant<int, next>());
            });
        __syncwarp();
#pragma unroll
        for (int i = 0; i < Slots; ++i)
        {
            const int r = i * kWarpLanes + lane, step = r < N ? scratch.steps[r] - j * Width : kUnpivoted;
            const Real scale = unsigned(step) < unsigned(Width) ? scratch.inverses[step] : Real(1);
#pragma unroll
            for (int c = 0; c < Width; ++c) v[i][c] = v[i][c] * scale;
            storeQuads(v[i], panel + r * Scratch::PanelStride);
        }
    }

    template <int N, class Real, int W, int Slots, int Width>
    __device__ void applyPanel(int lane, int j, Real (&v)[Slots][Width], const StripScratch<N, Real, W> &scratch,
                               const Real *panel, Real *pivot_rows)
    {
        using Scratch = StripScratch<N, Real, W>;
        constexpr int Per = QuadReals<Real>;
        bool kept[Slots];
#pragma unroll
        for (int i = 0; i < Slots; ++i)
        {
            const int r = i * kWarpLanes + lane, step = r < N ? scratch.steps[r] - j * Width : kUnpivoted;
            kept[i] = unsigned(step) >= unsigned(Width);
            if (!kept[i]) storeQuads(v[i], pivot_rows + step * Scratch::PivotStride);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < Slots; ++i)
#pragma unroll
            for (int c = 0; c < Width; ++c) v[i][c] = kept[i] ? v[i][c] : Real(0);
#pragma unroll
        for (int q = 0; q < QuadsOf<Real, Width>; ++q)
        {
            Real x[Slots][Per];
#pragma unroll
            for (int i = 0; i < Slots; ++i)
                loadQuads(panel + (i * kWarpLanes + lane) * Scratch::PanelStride + q * Per, x[i]);
#pragma unroll
            for (int e = 0; e < Per && q * Per + e < Width; ++e)
            {
                Real y[Width];
                loadQuads(pivot_rows + (q * Per + e) * Scratch::PivotStride, y);
#pragma unroll
                for (int i = 0; i < Slots; ++i)
#pragma unroll
                    for (int c = 0; c < Width; ++c) v[i][c] = multiplyAdd(x[i][e], y[c], v[i][c]);
            }
        }
    }
#endif
} // namespace sre
