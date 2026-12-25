#pragma once

#include "sre/runtime/batch_mask.hpp"
#include "sre/runtime/cuda_check.hpp"
#include "sre/team/team_kernels.cuh"
#include "sre/team/team_launcher.cuh"

#include <cstddef>
#include <utility>

namespace sre
{
    template <int W, class F>
    const TeamLauncher &teamLauncher()
    {
        static const TeamLauncher launcher = []
        {
            TeamKernels kernels{nullptr, (const void *)teamSlotsKernel<W, F>};
            if constexpr (!Team<W>::Block) kernels.shared_arenas = (const void *)teamItemsKernel<W, F>;
            return TeamLauncher(kernels, W, teamBytes<W, F>());
        }();
        return launcher;
    }

    template <int W, class F>
    bool sharedArenas(long items)
    {
        return teamLauncher<W, F>().fitsShared(items);
    }
    template <int W, class F>
    long teamSlots()
    {
        return teamLauncher<W, F>().get_slots();
    }
    template <int W, class F>
    std::size_t teamWorkspace()
    {
        return teamLauncher<W, F>().workspaceBytes();
    }

    template <int W, class F>
    void launchTeams(const BatchItems &items, const F &f, char *workspace, cudaStream_t stream)
    {
        teamLauncher<W, F>().launchOver(items, &f, workspace, stream);
    }
    template <int W, class F>
    void launchTeams(long items, const F &f, cudaStream_t stream)
    {
        static_assert(!Team<W>::Block, "block teams need a workspace");
        teamLauncher<W, F>().launchShared(BatchItems{items}, &f, stream);
    }

    template <int W, class... Params, class... Args>
    void launchClusters(void (*kernel)(Params...), long clusters, cudaStream_t stream, Args &&...args)
    {
        cudaLaunchAttribute cluster;
        const cudaLaunchConfig_t config = blockTeamLaunch(TeamShape{W}, clusters, stream, cluster);
        SRE_CUDA(cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...));
    }
} // namespace sre
