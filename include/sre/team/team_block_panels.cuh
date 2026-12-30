#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/linalg/reciprocal.hpp"
#include "sre/team/block_staging.cuh"
#include "sre/team/column_strips.cuh"
#include "sre/team/inverse_memory.hpp"
#include "sre/team/pivot_search.cuh"

#include <type_traits>
#include <utility>

namespace sre
{
#ifdef __CUDA_ARCH__
    // Packing the top 23 magnitude bits above the 8-bit row complement 255 - r lets one unsigned __reduce_max_sync
    // select the largest pivot and break ties toward the first row.
    inline constexpr unsigned kPivotRowMask = (1u << kPivotRowBits) - 1, kMagnitudeMask = 0x7fffffffu & ~kPivotRowMask;
    __device__ inline unsigned leadingBits(float x) { return __float_as_uint(x); }
    __device__ inline unsigned leadingBits(double x) { return unsigned(__double2hiint(x)); }
    __device__ inline unsigned leadingBits(DoubleFloat x) { return __float_as_uint(x.hi); }
    __device__ inline int pivotRow(unsigned key) { return int(kPivotRowMask - (key & kPivotRowMask)); }

    inline constexpr int kUnpivoted = -1;

    // Double-buffered panels let warps apply one factored panel while the owner of the next panel writes it, reusing
    // the panel buffer for initial load and final unpermuted writeback.
    template <int N, class Real, int W>
    struct InverseScratch
    {
        static constexpr InverseMemory Memory{N, Team<W>::BlockLanes};
        static constexpr int Panel = Memory.panel, Rows = Memory.rows, PanelRow = Memory.panel_row;
        using Strips = ColumnStrips<N, W, Panel>;
        static_assert(Rows <= 1 << kPivotRowBits, "rows fit the pivot key");
        int pivots[wholePackets(Strips::Size)], steps[Rows];
        Real inverses[wholePackets(Panel)];
        Real panels[2][Rows][PanelRow], pivot_rows[Strips::Warps][Panel][wholePackets(Strips::Width)];

        static constexpr unsigned long StagedBytes =
            blockTeamScratch(W) - sizeof(pivots) - sizeof(steps) - sizeof(inverses);
        __device__ Real *staged() { return panels[0][0]; }
    };
    template <int N, class Real, int W>
    using InverseStrips = typename InverseScratch<N, Real, W>::Strips;

    template <int Count, class F>
    __device__ void forIndices(F &&f)
    {
        [&]<int... I>(std::integer_sequence<int, I...>)
        { (f(std::integral_constant<int, I>()), ...); }(std::make_integer_sequence<int, Count>());
    }

    template <int Count, class Real>
    __device__ void storeUpTo(const Real (&row)[Count], int c, Real *to)
    {
        Real packet[kPacket];
#pragma unroll
        for (int q = 0; q < kPacket; ++q) packet[q] = c + q < Count ? row[c + q] : Real(0);
        storePacket<kPacket>(packet, to + c);
    }

    // Updating lookahead column kk + 1 first overlaps the next warp-wide pivot reduction and reciprocal with the
    // remaining in-panel column updates.
    template <int N, class Real, int W, int Slots, int Width>
    __device__ void factorPanel(const InverseStrips<N, Real, W> &strips, int panel, Real (&strip)[Slots][Width],
                                InverseScratch<N, Real, W> &scratch)
    {
        constexpr int Columns = InverseScratch<N, Real, W>::Panel;
        const int lane = strips.lane, first = panel * Columns;
        const Team<kWarpLanes> warp{lane};
        // Single-panel strips alias the factored copy so the compiler reuses the same registers.
        auto holds = [&](int column) { return Width == Columns || strips.column(column) / Columns == panel; };
        Real v[Slots][Columns] = {};
#pragma unroll
        for (int q = 0; q < Width; ++q)
#pragma unroll
            for (int i = 0; i < Slots; ++i) v[i][q % Columns] = holds(q) ? strip[i][q] : v[i][q % Columns];
        unsigned live[Slots], rank[Slots];
#pragma unroll
        for (int i = 0; i < Slots; ++i)
        {
            const int r = i * kWarpLanes + lane;
            const bool unused = r < InverseStrips<N, Real, W>::Size && scratch.steps[r] == kUnpivoted;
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
        Real candidate[Columns], candidate_inverse;
        auto ready = [&](auto column)
        {
#pragma unroll
            for (int c = 0; c < Columns; ++c)
            {
                candidate[c] = v[0][c];
#pragma unroll
                for (int i = 1; i < Slots; ++i) candidate[c] = i == best ? v[i][c] : candidate[c];
            }
            candidate_inverse = reciprocal(candidate[column]);
        };
        search(std::integral_constant<int, 0>());
        ready(std::integral_constant<int, 0>());
        forIndices<Columns>(
            [&](auto column)
            {
                constexpr int kk = column, next = kk + 1;
                const int p = pivotRow(top), owner = p % kWarpLanes;
                const Real inverse = teamShuffle(warp, candidate_inverse, owner);
                Real pivot_row[Columns], g[Slots];
#pragma unroll
                for (int c = 0; c < Columns; ++c)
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
                if constexpr (next < Columns)
                {
#pragma unroll
                    for (int i = 0; i < Slots; ++i) v[i][next] = multiplyAdd(-g[i], pivot_row[next], v[i][next]);
                    search(std::integral_constant<int, next>());
                }
#pragma unroll
                for (int i = 0; i < Slots; ++i)
#pragma unroll
                    for (int c = 0; c < Columns; ++c)
                        if (c != kk && c != next) v[i][c] = multiplyAdd(-g[i], pivot_row[c], v[i][c]);
                if (lane == 0)
                    scratch.pivots[first + kk] = p, scratch.steps[p] = first + kk, scratch.inverses[kk] = inverse;
                if constexpr (next < Columns) ready(std::integral_constant<int, next>());
            });
        __syncwarp();
#pragma unroll
        for (int i = 0; i < Slots; ++i)
        {
            const int r = strips.row(i), step = scratch.steps[r] - first;
            const Real scale = unsigned(step) < unsigned(Columns) ? scratch.inverses[step] : Real(1);
#pragma unroll
            for (int c = 0; c < Columns; ++c) v[i][c] = v[i][c] * scale;
#pragma unroll
            for (int c = 0; c < Columns; c += kPacket) storeUpTo<Columns>(v[i], c, scratch.panels[panel % 2][r]);
            // Resetting factored columns to the identity lets applyPanel accumulate their columns of the inverse.
#pragma unroll
            for (int q = 0; q < Width; ++q) strip[i][q] = holds(q) ? Real(q % Columns == step ? 1 : 0) : strip[i][q];
        }
    }

    template <int N, class Real, int W, int Slots, int Width>
    __device__ void applyPanel(const InverseStrips<N, Real, W> &strips, int panel, Real (&v)[Slots][Width],
                               InverseScratch<N, Real, W> &scratch)
    {
        constexpr int Columns = InverseScratch<N, Real, W>::Panel;
        const int first = panel * Columns;
        auto &pivot_rows = scratch.pivot_rows[strips.warp];
#pragma unroll
        for (int i = 0; i < Slots; ++i)
        {
            const int step = scratch.steps[strips.row(i)] - first;
            const bool pivot = unsigned(step) < unsigned(Columns);
            if (pivot)
#pragma unroll
                for (int c = 0; c < Width; c += kPacket) storeUpTo<Width>(v[i], c, pivot_rows[step]);
#pragma unroll
            for (int c = 0; c < Width; ++c) v[i][c] = pivot ? Real(0) : v[i][c];
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < Columns; k += kPacket)
        {
            Real x[Slots][kPacket];
#pragma unroll
            for (int i = 0; i < Slots; ++i) loadPacket<kPacket>(scratch.panels[panel % 2][strips.row(i)] + k, x[i]);
#pragma unroll
            for (int q = 0; q < kPacket; ++q)
#pragma unroll
                for (int c = 0; c < Width; c += kPacket)
                {
                    if (k + q >= Columns) continue;
                    Real y[kPacket];
                    loadPacket<kPacket>(pivot_rows[k + q] + c, y);
#pragma unroll
                    for (int i = 0; i < Slots; ++i)
#pragma unroll
                        for (int e = 0; e < kPacket; ++e)
                            if (c + e < Width) v[i][c + e] = multiplyAdd(x[i][q], y[e], v[i][c + e]);
                }
        }
    }
#endif
} // namespace sre
