#pragma once

#include "sre/legendre/dense_product_tables.hpp"
#include "sre/mapping/team_mapping.cuh"
#include "sre/mapping/team_workspace.hpp"
#include "sre/runtime/batch_mask.hpp"
#include "sre/runtime/cuda_check.hpp"
#include "sre/team/team_launcher.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>

namespace sre
{
    inline constexpr int kLaunchPasses = 4;

    // Hardware carves shared memory and L1 cache from a single 124 KB pool per SM. Capping the team carveout at 32 KB
    // leaves 92 KB of L1 for problem fields and fallback arenas, cutting latency by up to 10% over a 100 KB carveout.
    inline constexpr unsigned long kBlockPoolBytes = 124 * 1024;
    inline constexpr unsigned long kTeamCarveoutBytes = 32 * 1024;

    class FusedLauncher
    {
    public:
        FusedLauncher(const void *kernel, int lanes) : kernel_(kernel), lanes_(lanes)
        {
            if (teamBlocks(lanes) == 1)
            {
                shared_ = kTeamCarveoutBytes - deviceAttribute(cudaDevAttrReservedSharedMemoryPerBlock);
                // The explicit carveout hint keeps the driver from selecting a larger shared-memory tier than needed.
                SRE_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                              cudaSharedmemCarveoutMaxL1));
            }
            int blocks;
            SRE_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, lanes, shared_));
            blocks_ = long(blocks) * deviceAttribute(cudaDevAttrMultiProcessorCount);
        }

        int get_lanes() const { return lanes_; }
        long get_blocks() const { return blocks_; }
        std::size_t workspaceBytes(long batch, const FusedRequirements &requirements) const
        {
            const long ranks = ranksFor(batch, requirements);
            return teamsFor(batch, ranks) * ranks * requirements.block_bytes;
        }

        void launch(const void *program, const FusedRequirements &requirements, long batch, BatchMask mask,
                    DenseProductTables tables, char *workspace, cudaStream_t stream) const
        {
            int ranks = ranksFor(batch, requirements);
            const long teams = teamsFor(batch, ranks);
            cudaLaunchAttribute cluster;
            cluster.id = cudaLaunchAttributeClusterDimension;
            cluster.val.clusterDim = {unsigned(ranks), 1, 1};
            cudaLaunchConfig_t config = {};
            config.gridDim = dim3(unsigned(teams * ranks));
            config.blockDim = dim3(lanes_);
            config.dynamicSmemBytes = shared_;
            config.stream = stream;
            config.attrs = &cluster;
            config.numAttrs = ranks > 1;
            unsigned long shared = shared_, block_bytes = requirements.block_bytes;
            for (long first = 0; first < batch; first += kLaunchPasses * teams)
            {
                long end = std::min(batch, first + kLaunchPasses * teams);
                void *arguments[] = {const_cast<void *>(program),
                                     &tables,
                                     &mask,
                                     &first,
                                     &end,
                                     &ranks,
                                     &shared,
                                     &workspace,
                                     &block_bytes};
                SRE_CUDA(cudaLaunchKernelExC(&config, kernel_, arguments));
            }
        }

    private:
        int ranksFor(long batch, const FusedRequirements &requirements) const
        {
            int ranks = 1;
            while (deviceHasClusters() && 2 * ranks <= kClusterBlocks && 2 * ranks <= requirements.ranks &&
                   batch * 2 * ranks <= blocks_)
                ranks *= 2;
            return ranks;
        }
        long teamsFor(long batch, long ranks) const { return std::min(batch, blocks_ / ranks); }

        const void *kernel_;
        int lanes_;
        unsigned long shared_ = 0;
        long blocks_;
    };
} // namespace sre
