#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    // ScanPlan indexes the multi-level chunk pyramid of Section VI-E. Each level above the leaves summarizes
    // contiguous chunks of length items until the root fits in a single chunk.
    inline constexpr int MaxScanLevels = 16;

    struct ScanPlan
    {
        int batch;
        int length;
        int levels;
        int counts[MaxScanLevels];
        long offsets[MaxScanLevels];
        long upper_items;

        ScanPlan(int batch_count, int items, int chunk_length) : batch(batch_count), length(chunk_length), levels(0)
        {
            counts[0] = items;
            offsets[0] = 0;
            upper_items = 0;
            while (counts[levels] > length)
            {
                const int next = (counts[levels] + length - 1) / length;
                ++levels;
                counts[levels] = next;
                offsets[levels] = upper_items;
                upper_items += next;
            }
        }

        SRE_HD int chunkBegin(int c) const { return c * length; }
        SRE_HD int chunkEnd(int level, int c) const
        {
            const int end = (c + 1) * length;
            return end < counts[level] ? end : counts[level];
        }
    };

    // Host graph capture walks the level counts through host. Device kernels read device in global memory so runtime
    // level indexing never spills ScanPlan to thread-local memory.
    struct ScanLevels
    {
        const ScanPlan *host, *device;

        SRE_HD const ScanPlan &get() const
        {
#ifdef __CUDA_ARCH__
            return *device;
#else
            return *host;
#endif
        }
    };

    template <class F>
    struct LeveledFields
    {
        F *level0;
        F *upper;
        int entries;

        SRE_HD LeveledFields from(const ScanPlan &plan, long b) const
        {
            return {level0 + b * entries * plan.counts[0], upper + b * entries * plan.upper_items, entries};
        }

        SRE_HD F *view(const ScanPlan &plan, int b, int level, long &stride) const
        {
            stride = plan.counts[level];
            if (level == 0) return level0 + long(b) * entries * plan.counts[0];
            return upper + long(b) * entries * plan.upper_items + plan.offsets[level] * entries;
        }
    };
} // namespace sre
