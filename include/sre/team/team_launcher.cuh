#pragma once

#include "sre/runtime/batch_mask.hpp"
#include "sre/runtime/cuda_check.hpp"
#include "sre/team/team_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>

namespace sre
{
    // Processing at most four items per resident slot bounds kernel duration and keeps striding teams on nearby views
    // that share L2 cache lines.
    inline constexpr long kTeamItemsPerSlot = 4;
    inline constexpr int kWarpSchedulers = 4;

    inline int deviceAttribute(cudaDeviceAttr attribute)
    {
        int device, value;
        SRE_CUDA(cudaGetDevice(&device));
        SRE_CUDA(cudaDeviceGetAttribute(&value, attribute, device));
        return value;
    }

    inline bool deviceHasClusters()
    {
        constexpr int kFirstClusterCapability = 9;
        static const bool clusters = deviceAttribute(cudaDevAttrComputeCapabilityMajor) >= kFirstClusterCapability;
        return clusters;
    }

    inline cudaLaunchConfig_t blockTeamLaunch(const TeamShape &shape, long teams, cudaStream_t stream,
                                              cudaLaunchAttribute &cluster)
    {
        cluster.id = cudaLaunchAttributeClusterDimension;
        cluster.val.clusterDim = {unsigned(shape.ranks()), 1, 1};
        cudaLaunchConfig_t config = {};
        config.gridDim = dim3(unsigned(teams * shape.ranks()));
        config.blockDim = dim3(shape.threads());
        config.dynamicSmemBytes = blockTeamScratch(shape.width);
        config.stream = stream;
        config.attrs = &cluster;
        config.numAttrs = shape.ranks() > 1;
        return config;
    }

    struct TeamKernels
    {
        const void *shared_arenas;
        const void *global_slots;
    };

    class TeamLauncher
    {
    public:
        TeamLauncher(const TeamKernels &kernels, int width, unsigned long bytes)
            : kernels_(kernels), shape_{width}, bytes_(bytes)
        {
            if (!shape_.block()) measureShared();
            slots_ = residentSlots();
        }

        long get_slots() const { return slots_; }

        // Warp-segment arenas stay in shared memory when residency sustains at least one warp per scheduler or fits
        // every item in one wave. Larger arenas spill to L1-cached global slots so registers rather than shared memory
        // govern occupancy.
        bool fitsShared(long items) const
        {
            return !shape_.block() && (shared_warps_ >= kWarpSchedulers || items <= shared_teams_);
        }
        std::size_t workspaceBytes() const
        {
            return !shape_.block() && shared_warps_ >= kWarpSchedulers ? 0 : std::size_t(slots_) * bytes_;
        }

        void launchShared(const BatchItems &items, const void *phase, cudaStream_t stream) const
        {
            BatchItems all = items;
            unsigned long bytes = shape_.width == 1 ? 0 : bytes_;
            cudaLaunchConfig_t config = {};
            config.gridDim = dim3(unsigned((items.count + shared_per_block_ - 1) / shared_per_block_));
            config.blockDim = dim3(shared_per_block_ * shape_.width);
            config.dynamicSmemBytes = bytes * shared_per_block_;
            config.stream = stream;
            void *arguments[] = {&all, &bytes, const_cast<void *>(phase)};
            SRE_CUDA(cudaLaunchKernelExC(&config, kernels_.shared_arenas, arguments));
        }

        void launchOver(const BatchItems &items, const void *phase, char *workspace, cudaStream_t stream) const
        {
            if (fitsShared(items.count)) return launchShared(items, phase, stream);
            const long window = kTeamItemsPerSlot * slots_;
            unsigned long bytes = bytes_;
            for (long first = 0; first < items.count; first += window)
            {
                BatchItems part{std::min(items.count, first + window), items.per_problem, items.mask};
                cudaLaunchAttribute cluster;
                const cudaLaunchConfig_t config = slotsLaunch(std::min(slots_, part.count - first), stream, cluster);
                void *arguments[] = {&part, &first, &bytes, &workspace, const_cast<void *>(phase)};
                SRE_CUDA(cudaLaunchKernelExC(&config, kernels_.global_slots, arguments));
            }
        }

    private:
        cudaLaunchConfig_t slotsLaunch(long teams, cudaStream_t stream, cudaLaunchAttribute &cluster) const
        {
            if (shape_.block()) return blockTeamLaunch(shape_, teams, stream, cluster);
            cudaLaunchConfig_t config = {};
            config.gridDim = dim3(unsigned((teams + shape_.perBlock() - 1) / shape_.perBlock()));
            config.blockDim = dim3(shape_.threads());
            config.stream = stream;
            return config;
        }

        void measureShared()
        {
            shared_per_block_ = shape_.perBlock();
            if (bytes_ > 0)
                shared_per_block_ = int(std::min<unsigned long>(
                    shared_per_block_, deviceAttribute(cudaDevAttrMaxSharedMemoryPerBlockOptin) / bytes_));
            // Arenas exceeding per-block opt-in shared memory fall back exclusively to global workspace slots.
            if (shared_per_block_ == 0) return;
            SRE_CUDA(cudaFuncSetAttribute(kernels_.shared_arenas, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          int(bytes_ * shared_per_block_)));
            const int threads = shared_per_block_ * shape_.width;
            const int blocks = residentBlocks(kernels_.shared_arenas, threads, bytes_ * shared_per_block_);
            shared_teams_ = long(blocks) * deviceAttribute(cudaDevAttrMultiProcessorCount) * shared_per_block_;
            shared_warps_ = blocks * ((threads + kWarpLanes - 1) / kWarpLanes);
        }

        long residentSlots() const
        {
            if (shape_.ranks() > 1)
            {
                cudaLaunchAttribute cluster;
                const cudaLaunchConfig_t config = blockTeamLaunch(shape_, 1, nullptr, cluster);
                int clusters;
                SRE_CUDA(cudaOccupancyMaxActiveClusters(&clusters, kernels_.global_slots, &config));
                return clusters;
            }
            const std::size_t shared = shape_.block() ? blockTeamScratch(shape_.width) : 0;
            return long(residentBlocks(kernels_.global_slots, shape_.threads(), shared)) *
                   deviceAttribute(cudaDevAttrMultiProcessorCount) * shape_.perBlock();
        }

        static int residentBlocks(const void *kernel, int threads, std::size_t shared)
        {
            int blocks;
            SRE_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, shared));
            return blocks;
        }

        TeamKernels kernels_;
        TeamShape shape_;
        unsigned long bytes_;
        int shared_per_block_ = 0;
        long shared_teams_ = 0;
        int shared_warps_ = 0;
        long slots_;
    };
} // namespace sre
