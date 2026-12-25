#pragma once

#include "sre/team/team.cuh"

#include <cstring>

namespace sre
{
    // For N > 32, each warp owns a vertical column strip across all N rows in registers so rows never migrate between
    // warps during elimination. Shared-memory panel and staging strides pad to odd multiples so simultaneous per-lane
    // accesses spread across distinct banks.
    constexpr int stripWidth(int n, int warps)
    {
        int width = (n + warps - 1) / warps;
        while (n % width != 0) ++width;
        return width;
    }

    template <int N, int W>
    struct StripShape
    {
        static constexpr int Warps = W / kWarpLanes, Slots = (N + kWarpLanes - 1) / kWarpLanes;
        static constexpr int Width = stripWidth(N, Warps), Strips = N / Width, Rows = Slots * kWarpLanes;
    };

    template <class Real>
    inline constexpr int QuadReals = int(16 / sizeof(Real));
    template <class Real, int Count>
    inline constexpr int QuadsOf = (Count + QuadReals<Real> - 1) / QuadReals<Real>;

    template <int N, class Real, int W>
    struct StripScratch
    {
        using Shape = StripShape<N, W>;
        static constexpr int Width = Shape::Width, PanelQuads = QuadsOf<Real, Width> | 1;
        static constexpr int PanelStride = PanelQuads * QuadReals<Real>,
                             PivotStride = QuadsOf<Real, Width> * QuadReals<Real>;
        static constexpr int PanelSize = Shape::Rows * PanelStride, PivotRowsSize = Width * PivotStride;
        static constexpr int LoadStride = Width | 1, StoreStride = N | 1;
        static constexpr int PanelReals = 2 * PanelSize + Shape::Warps * PivotRowsSize + Width;
        static constexpr int StagedReals = Shape::Warps * kWarpLanes * LoadStride > kWarpLanes *StoreStride
                                               ? Shape::Warps * kWarpLanes * LoadStride
                                               : kWarpLanes * StoreStride;
        static constexpr int Reals = PanelReals > StagedReals ? PanelReals : StagedReals;
        static_assert(Reals * sizeof(Real) + 2 * N * sizeof(int) <= kBlockTeamScratch, "the inverse fits the scratch");

        Real *panels, *pivot_rows, *inverses, *staged;
        int *pivots, *steps;

        SRE_HD explicit StripScratch(char *scratch)
            : panels(reinterpret_cast<Real *>(scratch)), pivot_rows(panels + 2 * PanelSize),
              inverses(pivot_rows + Shape::Warps * PivotRowsSize), staged(panels),
              pivots(reinterpret_cast<int *>(panels + Reals)), steps(pivots + N)
        {
        }
    };

    inline constexpr int kUnpivoted = -1;

#ifdef __CUDA_ARCH__
    template <int Count, class Real>
    __device__ void loadQuads(const Real *from, Real (&to)[Count])
    {
#pragma unroll
        for (int q = 0; q < QuadsOf<Real, Count>; ++q)
        {
            const int4 bits = reinterpret_cast<const int4 *>(from)[q];
            Real quad[QuadReals<Real>];
            memcpy(quad, &bits, sizeof(bits));
#pragma unroll
            for (int e = 0; e < QuadReals<Real>; ++e)
                if (q * QuadReals<Real> + e < Count) to[q * QuadReals<Real> + e] = quad[e];
        }
    }

    template <int Count, class Real>
    __device__ void storeQuads(const Real (&from)[Count], Real *to)
    {
#pragma unroll
        for (int q = 0; q < QuadsOf<Real, Count>; ++q)
        {
            Real quad[QuadReals<Real>];
#pragma unroll
            for (int e = 0; e < QuadReals<Real>; ++e)
                quad[e] = q * QuadReals<Real> + e < Count ? from[q * QuadReals<Real> + e] : Real(0);
            int4 bits;
            memcpy(&bits, quad, sizeof(bits));
            reinterpret_cast<int4 *>(to)[q] = bits;
        }
    }

    template <int N, class Real, int W, int Slots, int Width>
    __device__ void loadStrips(const Team<W> &team, const Real *a, const StripScratch<N, Real, W> &scratch,
                               Real (&v)[Slots][Width])
    {
        using Scratch = StripScratch<N, Real, W>;
        const int warp = team.lane / kWarpLanes, lane = team.lane % kWarpLanes;
        team.template forEach<N>([&](int r) { scratch.steps[r] = kUnpivoted; });
        if (warp >= Scratch::Shape::Strips) return;
        Real fetched[Slots][Width];
#pragma unroll
        for (int i = 0; i < Slots; ++i)
#pragma unroll
            for (int m = 0; m < Width; ++m)
            {
                const int e = (i * Width + m) * kWarpLanes + lane, r = e / Width;
                fetched[i][m] = r < N ? a[r * N + warp * Width + e % Width] : Real(0);
            }
        Real *staged = scratch.staged + warp * kWarpLanes * Scratch::LoadStride;
#pragma unroll
        for (int i = 0; i < Slots; ++i)
        {
#pragma unroll
            for (int m = 0; m < Width; ++m)
            {
                const int e = m * kWarpLanes + lane;
                staged[e / Width * Scratch::LoadStride + e % Width] = fetched[i][m];
            }
            __syncwarp();
#pragma unroll
            for (int c = 0; c < Width; ++c) v[i][c] = staged[lane * Scratch::LoadStride + c];
            __syncwarp();
        }
    }

    template <int N, class Real, int W, int Slots, int Width>
    __device__ void storeStrips(const Team<W> &team, Real *a, const StripScratch<N, Real, W> &scratch,
                                const Real (&v)[Slots][Width])
    {
        using Scratch = StripScratch<N, Real, W>;
        constexpr int RowLanes = W / kWarpLanes, RowEntries = (N + RowLanes - 1) / RowLanes;
        const int warp = team.lane / kWarpLanes, lane = team.lane % kWarpLanes, row = team.lane / RowLanes,
                  first = team.lane % RowLanes;
        const bool strip = warp < Scratch::Shape::Strips;
        int columns[Width];
#pragma unroll
        for (int c = 0; c < Width; ++c) columns[c] = strip ? scratch.pivots[warp * Width + c] : 0;
#pragma unroll
        for (int i = 0; i < Slots; ++i)
        {
            if (strip && i * kWarpLanes + lane < N)
#pragma unroll
                for (int c = 0; c < Width; ++c) scratch.staged[lane * Scratch::StoreStride + columns[c]] = v[i][c];
            __syncthreads();
            if (i * kWarpLanes + row < N)
            {
                Real *out = a + scratch.steps[i * kWarpLanes + row] * N;
                const Real *in = scratch.staged + row * Scratch::StoreStride;
#pragma unroll
                for (int m = 0; m < RowEntries; ++m)
                    if (first + m * RowLanes < N) out[first + m * RowLanes] = in[first + m * RowLanes];
            }
            __syncthreads();
        }
    }
#endif
} // namespace sre
