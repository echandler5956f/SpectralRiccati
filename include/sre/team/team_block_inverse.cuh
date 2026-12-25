#pragma once

#include "sre/team/team_block_panels.cuh"
#include "sre/team/team_block_strips.cuh"

namespace sre
{
    // Inlining stripInverse inside blockInverse works around a CUDA 13.4 ptxas stack-frame bug where separate device
    // compilation let callee spill slots overwrite the caller frame.
#ifdef __CUDA_ARCH__
    template <int N, class Real, int W>
    __device__ void stripInverse(const Team<W> &team, Real *a)
    {
        using Scratch = StripScratch<N, Real, W>;
        using Shape = typename Scratch::Shape;
        static_assert(N <= (1 << kPivotRowBits), "rows fit the pivot key");
        const Scratch scratch(team.scratch);
        const int warp = team.lane / kWarpLanes, lane = team.lane % kWarpLanes;
        Real v[Shape::Slots][Shape::Width];
        loadStrips<N>(team, a, scratch, v);
        __syncthreads();
        for (int j = 0; j < Shape::Strips; ++j)
        {
            Real *panel = scratch.panels + j % 2 * Scratch::PanelSize;
            if (warp == j) factorPanel<N>(lane, j, v, scratch, panel);
            __syncthreads();
            if (warp < Shape::Strips && warp != j)
                applyPanel<N>(lane, j, v, scratch, panel, scratch.pivot_rows + warp * Scratch::PivotRowsSize);
        }
        __syncthreads();
        storeStrips<N>(team, a, scratch, v);
    }
#endif

    template <int N, class Real, int W>
    SRE_HD void blockInverse(const Team<W> &team, Real *a)
    {
#ifdef __CUDA_ARCH__
        if constexpr (N <= kWarpLanes)
        {
            if (team.lane < kWarpLanes) teamInverse<N>(Team<kWarpLanes>{team.lane}, a);
        }
        else stripInverse<N>(team, a);
        __syncthreads();
#endif
    }
} // namespace sre
