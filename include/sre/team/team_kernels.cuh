#pragma once

#include "sre/runtime/batch_mask.hpp"
#include "sre/runtime/launch.hpp"
#include "sre/team/team.cuh"

namespace sre
{
    // Launching full-warp teams at one warp per block lets large 2n x 2n scratch arenas opt into raised per-block
    // shared memory while spreading moderate view counts across all SMs.
    struct TeamShape
    {
        int width;

        SRE_HD constexpr bool block() const { return width > kWarpLanes; }
        SRE_HD constexpr int ranks() const { return width > kBlockTeamLanes ? width / kBlockTeamLanes : 1; }
        SRE_HD constexpr int perBlock() const { return width >= kWarpLanes ? 1 : kThreadsPerBlock / width; }
        SRE_HD constexpr int threads() const { return perBlock() * (width / ranks()); }
        // Running kBlockTeamLanes / width narrow blocks per SM preserves the per-lane register budget of a 512-lane
        // block.
        SRE_HD constexpr int perProcessor() const
        {
            return width >= kWarpLanes && width < kBlockTeamLanes ? kBlockTeamLanes / width : 1;
        }
    };

    // Widening block-level item teams into 4-block clusters keeps idle SMs occupied on small batches and speeds up
    // distributed matrix products by 1.7x-2.6x despite the cluster barrier cost.
    inline constexpr int kItemClusterBlocks = 4;
    template <int W>
    inline constexpr int WiderTeam = Team<W>::Block && !Team<W>::Cluster ? kItemClusterBlocks * W : 0;

    template <int W>
    __device__ Team<W> blockTeam(char *scratch)
    {
        return {int(blockIdx.x % Team<W>::Ranks * Team<W>::BlockLanes + threadIdx.x), 0xffffffffu, scratch};
    }

    template <int W>
    __device__ Team<W> segmentTeam()
    {
        const unsigned segment = W == 32 ? 0xffffffffu : ((1u << W) - 1) << (threadIdx.x % 32 / W * W);
        return {int(threadIdx.x % W), segment};
    }

    template <int W, class F>
    __global__ void __launch_bounds__(TeamShape{W}.threads())
        teamItemsKernel(BatchItems items, unsigned long bytes, F f)
    {
        static_assert(!Team<W>::Block, "block teams take slots");
        extern __shared__ __align__(16) char shared[];
        const int slot = threadIdx.x / W;
        const long item = long(blockIdx.x) * (blockDim.x / W) + slot;
        if (item >= items.count) return;
        const long b = item / items.per_problem;
        if (!items.mask.keeps(b)) return;
        TeamArena<W> arena{shared + slot * bytes};
        typename F::template Work<W> work(arena);
        f(segmentTeam<W>(), int(b), int(item - b * items.per_problem), work);
    }

    template <int W, class F>
    __global__ void __launch_bounds__(TeamShape{W}.threads(), TeamShape{W}.perProcessor())
        teamSlotsKernel(BatchItems items, long first, unsigned long bytes, char *workspace, F f)
    {
        extern __shared__ __align__(16) char shared[];
        long slot, slots;
        Team<W> team;
        if constexpr (Team<W>::Block)
        {
            slot = blockIdx.x / Team<W>::Ranks;
            slots = gridDim.x / Team<W>::Ranks;
            team = blockTeam<W>(shared);
        }
        else
        {
            constexpr int PerBlock = TeamShape{W}.perBlock();
            slot = long(blockIdx.x) * PerBlock + threadIdx.x / W;
            slots = long(gridDim.x) * PerBlock;
            team = segmentTeam<W>();
        }
        for (long item = first + slot; item < items.count; item += slots)
        {
            const long b = item / items.per_problem;
            if (!items.mask.keeps(b)) continue;
            TeamArena<W> arena{workspace + slot * bytes};
            typename F::template Work<W> work(arena);
            f(team, int(b), int(item - b * items.per_problem), work);
            team.sync();
        }
    }
} // namespace sre
