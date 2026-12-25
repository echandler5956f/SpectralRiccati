#pragma once

#include "sre/runtime/batch_mask.hpp"
#include "sre/runtime/cuda_check.hpp"
#include "sre/runtime/launch.hpp"
#include "sre/team/part_lanes.cuh"
#include "sre/team/team_launcher.cuh"

#include <cuda_runtime.h>

namespace sre
{
    class PartLauncher
    {
    public:
        explicit PartLauncher(const void *kernel) : kernel_(kernel)
        {
            int blocks;
            SRE_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kWarpThreads, 0));
            resident_lanes_ = long(blocks) * deviceAttribute(cudaDevAttrMultiProcessorCount) * kWarpThreads;
        }

        void launch(const BatchItems &items, int parts, const void *phase, cudaStream_t stream) const
        {
            const int width = partTeamWidth(parts, widestPartTeam(items.count, resident_lanes_));
            cudaLaunchConfig_t config = {};
            config.gridDim = dim3(warpBlocksFor(items.count * width));
            config.blockDim = dim3(kWarpThreads);
            config.stream = stream;
            void *arguments[] = {const_cast<BatchItems *>(&items), const_cast<int *>(&width),
                                 const_cast<void *>(phase)};
            SRE_CUDA(cudaLaunchKernelExC(&config, kernel_, arguments));
        }

    private:
        const void *kernel_;
        long resident_lanes_;
    };
} // namespace sre
