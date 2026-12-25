#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    inline constexpr int kLoadBatch = 8;

    template <class F>
    SRE_HD void forBatches(int count, F &&f)
    {
        int i = 0;
        for (; i + kLoadBatch <= count; i += kLoadBatch)
        {
#pragma unroll
            for (int u = 0; u < kLoadBatch; ++u) f(i + u);
        }
        for (; i < count; ++i) f(i);
    }

    // Staging kLoadBatch loads into registers ahead of stores overlaps memory latency when potential aliasing prevents
    // compiler load hoisting. Clamping tail indices to count - 1 keeps all loads unpredicated.
    template <class Load, class Use>
    SRE_HD void forStagedBatches(int count, Load &&load, Use &&use)
    {
        for (int i = 0; i < count; i += kLoadBatch)
        {
            decltype(load(0)) staged[kLoadBatch];
#pragma unroll
            for (int u = 0; u < kLoadBatch; ++u) staged[u] = load(i + u < count ? i + u : count - 1);
#pragma unroll
            for (int u = 0; u < kLoadBatch; ++u)
                if (i + u < count) use(i + u, staged[u]);
        }
    }
} // namespace sre
