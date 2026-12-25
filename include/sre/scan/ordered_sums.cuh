#pragma once

#include "sre/mapping/mapping.hpp"
#include "sre/runtime/host_device.hpp"
#include "sre/team/team.cuh"

namespace sre
{
    // Fixed 32-lane warp tree reductions evaluate nodal inner products in identical associative order under both
    // GridMapping and TeamMapping, so switching execution mappings leaves floating-point residuals bit-identical.
    inline constexpr int kSumFanIn = kWarpLanes;

    SRE_HD long sumChunks(long count) { return (count + kSumFanIn - 1) / kSumFanIn; }

    SRE_HD long sumCapacity(long count)
    {
        long capacity = 0;
        do
        {
            count = sumChunks(count);
            capacity += count;
        } while (count > 1);
        return capacity;
    }

    struct NoWork
    {
        template <int W>
        struct Work
        {
            SRE_HD explicit Work(TeamArena<W> &) {}
        };
    };

    // Within each 32-element reduction leaf, a GPU warp assigns one term per lane whereas Team<kVectorThread> sums all
    // 32 terms sequentially in the identical tree topology.
    template <int W, class F>
    SRE_HD void forChunk(const Team<W> &team, long count, int c, F &&f)
    {
        const long end = (c + 1L) * kSumFanIn;
        team.forRange(c * kSumFanIn, int(end < count ? end : count), f);
    }

    template <int K, class Value>
    struct SumNodeTerms : NoWork
    {
        long count, capacity;
        Value value;
        double *partials;

        template <int W>
        SRE_DEVICE void operator()(const Team<W> &team, int b, int c, Work<W> &) const
        {
            double terms[K] = {};
            forChunk(team, count, c,
                     [&](int i)
                     {
                         double own[K] = {};
                         value(b, i, own);
                         for (int k = 0; k < K; ++k) terms[k] += own[k];
                     });
            for (int k = 0; k < K; ++k)
            {
                const double sum = team.sum(terms[k]);
                if (team.lane == 0) partials[(long(b) * K + k) * capacity + c] = sum;
            }
            team.sync();
        }
    };

    template <class T>
    struct SumPartials : NoWork
    {
        int rows, row_capacity, sum_stride;
        long count, capacity, in, out;
        T *partials, *sums;

        template <int W>
        SRE_DEVICE void operator()(const Team<W> &team, int b, int item, Work<W> &) const
        {
            const int chunks = int(sumChunks(count)), r = item / chunks, c = item % chunks;
            T *row = partials + (long(b) * row_capacity + r) * capacity;
            T own = 0;
            forChunk(team, count, c, [&](int e) { own += row[in + e]; });
            const T sum = team.sum(own);
            if (team.lane == 0) (chunks == 1 ? sums[long(b) * sum_stride + r] : row[out + c]) = sum;
            team.sync();
        }
    };

    SRE_MAPPED
    template <IsMapping Map, class T>
    SRE_HD void sumPartials(Map &map, int rows, int row_capacity, int sum_stride, long count, long capacity,
                            T *partials, T *sums)
    {
        for (long in = 0;; in += count, count = sumChunks(count))
        {
            map.template items<kSumFanIn>(
                rows * sumChunks(count),
                SumPartials<T>{{}, rows, row_capacity, sum_stride, count, capacity, in, in + count, partials, sums});
            if (count <= kSumFanIn) return;
        }
    }

    SRE_MAPPED
    template <int K, IsMapping Map, class Value>
    SRE_HD void sumNodeTerms(Map &map, long count, const Value &value, double *partials, double *sums)
    {
        const long capacity = sumCapacity(count);
        map.template items<kSumFanIn>(sumChunks(count), SumNodeTerms<K, Value>{{}, count, capacity, value, partials});
        sumPartials(map, K, K, K, sumChunks(count), capacity, partials, sums);
    }
} // namespace sre
