#pragma once

#include "sre/runtime/batch_mask.hpp"
#include "sre/runtime/launch.hpp"
#include "sre/team/part_lanes.hpp"
#include "sre/team/team.cuh"

namespace sre
{
    __device__ inline PartLanes threadPartLanes(int width)
    {
        const unsigned first = threadIdx.x % kWarpLanes / width * width;
        return {int(threadIdx.x % width), width, unsigned((1ull << width) - 1) << first};
    }

    template <class F>
    __global__ void __launch_bounds__(kWarpThreads) partItemsKernel(BatchItems items, int width, F f)
    {
        const long thread = long(blockIdx.x) * blockDim.x + threadIdx.x, b = thread / (items.per_problem * width);
        if (b * items.per_problem >= items.count || !items.mask.keeps(b)) return;
        const PartLanes lanes = threadPartLanes(partTeamWidth(f.parts(int(b)), width));
        const long i = (thread - b * items.per_problem * width) / lanes.width;
        if (i < items.per_problem) f(lanes, int(b), int(i));
    }
} // namespace sre
