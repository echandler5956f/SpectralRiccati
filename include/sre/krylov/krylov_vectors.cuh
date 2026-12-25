#pragma once

#include "sre/mapping/mapping.hpp"
#include "sre/runtime/field_runs.cuh"
#include "sre/runtime/host_device.hpp"
#include "sre/runtime/load_batches.hpp"
#include "sre/scan/ordered_sums.cuh"
#include "sre/team/team.cuh"

namespace sre
{
    // Chunking inner products in multiples of 32 entries per lane reduces short horizons in one kernel launch.
    // Long horizons cap the chunk count per field so million-stage grids saturate the device without tiny blocks.
    inline constexpr long kDotLaneEntries = 32, kDotChunks = 1024;

    SRE_HD long dotChunkEntries(long length)
    {
        const long share = (length + kDotChunks * kWarpLanes - 1) / (kDotChunks * kWarpLanes);
        const long lane = (share + kDotLaneEntries - 1) / kDotLaneEntries * kDotLaneEntries;
        return kWarpLanes * lane;
    }
    SRE_HD long dotChunks(long length) { return (length + dotChunkEntries(length) - 1) / dotChunkEntries(length); }

    template <class K>
    struct DotChunks : NoWork
    {
        long length, stride;
        int fields, row_capacity, sum_stride;
        long entries, capacity;
        int chunks;
        const K *x, *y;
        K *partials, *sums;

        template <int W>
        SRE_DEVICE void operator()(const Team<W> &team, int b, int item, Work<W> &) const
        {
            constexpr long Step = Team<W>::Width * FieldRun<K>;
            const int i = item / chunks, c = item % chunks;
            const long end = (c + 1) * entries < length ? (c + 1) * entries : length;
            const long first = c * entries + long(team.lane) * FieldRun<K>;
            const K *xl = x + i * stride + b * length + first, *yl = y + b * length + first;
            K sum = 0;
            forBatches(first < end ? int((end - first + Step - 1) / Step) : 0, [&](int n)
                       { sum += dot(loadRun<FieldRun<K>>(xl + n * Step), loadRun<FieldRun<K>>(yl + n * Step)); });
            sum = team.sum(sum);
            if (team.lane == 0)
                (chunks == 1 ? sums[long(b) * sum_stride + i] : partials[(long(b) * row_capacity + i) * capacity + c]) =
                    sum;
            team.sync();
        }
    };

    SRE_HD long dotCapacity(long length) { return dotChunks(length) + sumCapacity(dotChunks(length)); }

    SRE_MAPPED
    template <IsMapping Map, class K>
    SRE_HD void dotProducts(Map &map, long length, long stride, int fields, int row_capacity, int out_stride,
                            const K *x, const K *y, K *partials, K *out)
    {
        const long chunks = dotChunks(length), capacity = dotCapacity(length);
        map.template items<kWarpLanes>(fields * chunks, DotChunks<K>{{},
                                                                     length,
                                                                     stride,
                                                                     fields,
                                                                     row_capacity,
                                                                     out_stride,
                                                                     dotChunkEntries(length),
                                                                     capacity,
                                                                     int(chunks),
                                                                     x,
                                                                     y,
                                                                     partials,
                                                                     out});
        if (chunks > 1) sumPartials(map, fields, row_capacity, out_stride, chunks, capacity, partials, out);
    }

    template <class K>
    struct SubtractCombination
    {
        long length, stride;
        int count, row_capacity;
        const K *x, *coefficients;
        K *y;

        SRE_DEVICE void operator()(int b, int q) const
        {
            const K *c = coefficients + long(b) * row_capacity;
            FieldEntries<K> sum{};
            forBatches(count, [&](int i) { sum = scaledAdd(c[i], fieldRun(x + i * stride, length, b, q), sum); });
            storeFieldRun(y, length, b, q, fieldRun(y, length, b, q) - sum);
        }
    };

    template <class K>
    struct Correction
    {
        long length, stride;
        int row_capacity;
        const int *counts;
        const K *x, *coefficients;
        K *d, *y;

        SRE_DEVICE void operator()(int b, int q) const
        {
            const K *c = coefficients + long(b) * row_capacity;
            FieldEntries<K> sum{};
            forBatches(counts[b], [&](int i) { sum = scaledAdd(c[i], fieldRun(x + i * stride, length, b, q), sum); });
            storeFieldRun(d, length, b, q, sum);
            storeFieldRun(y, length, b, q, fieldRun(y, length, b, q) + sum);
        }
    };
} // namespace sre
