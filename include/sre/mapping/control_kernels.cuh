#pragma once

#include "sre/runtime/batch_mask.hpp"
#include "sre/runtime/host_device.hpp"
#include "sre/runtime/launch.hpp"

#include <cuda_runtime.h>

namespace sre
{
    inline constexpr int kMaxConditionUses = 96;

    // One logical solver condition may govern many unrolled graph nodes, such as every guarded Arnoldi step in a
    // Krylov cycle. Arming every registered handle on each vote lets an upstream vote control nodes captured later.
    struct ConditionUses
    {
        int count;
        cudaGraphConditionalHandle handles[kMaxConditionUses];
    };

    struct Vote
    {
        BatchMask mask;
        const ConditionUses *uses;
    };

    template <int Count>
    struct Votes
    {
        Vote votes[Count > 0 ? Count : 1];
    };

    struct NoControl
    {
        SRE_HD void operator()(int) const {}
    };

    template <class F>
    __global__ void threadsKernel(BatchItems entries, F f)
    {
        const long t = long(blockIdx.x) * blockDim.x + threadIdx.x;
        if (t >= entries.count) return;
        const long b = t / entries.per_problem;
        if (entries.mask.keeps(b)) f(int(b), int(t - b * entries.per_problem));
    }

    template <class F, int Count>
    __global__ void __launch_bounds__(kControlThreads) controlKernel(int batch, BatchMask mask, F f, Votes<Count> votes)
    {
        for (int b = threadIdx.x; b < batch; b += kControlThreads)
            if (mask.keeps(b)) f(b);
        for (int v = 0; v < Count; ++v)
        {
            const Vote vote = votes.votes[v];
            bool any = false;
            for (int b = threadIdx.x; b < batch; b += kControlThreads) any = any || vote.mask.keeps(b);
            any = __syncthreads_or(any);
            if (threadIdx.x != 0) continue;
            for (int u = 0; u < vote.uses->count; ++u) cudaGraphSetConditional(vote.uses->handles[u], any);
        }
    }
} // namespace sre
