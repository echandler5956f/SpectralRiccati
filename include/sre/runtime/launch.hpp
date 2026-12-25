#pragma once

namespace sre
{
    inline constexpr int kThreadsPerBlock = 128;

    inline unsigned blocksFor(long items) { return unsigned((items + kThreadsPerBlock - 1) / kThreadsPerBlock); }

    inline constexpr int kWarpThreads = 32;

    inline unsigned warpBlocksFor(long items) { return unsigned((items + kWarpThreads - 1) / kWarpThreads); }

    // Running batch control updates in a single 1024-thread block lets one __syncthreads_or reduction arm CUDA Graph
    // conditional handles in the same launch.
    inline constexpr int kControlThreads = 1024;
} // namespace sre
