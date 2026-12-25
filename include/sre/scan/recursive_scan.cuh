#pragma once

#include "sre/mapping/mapping.hpp"
#include "sre/runtime/host_device.hpp"
#include "sre/scan/scan_plan.hpp"
#include "sre/team/team.cuh"

#include <concepts>

namespace sre
{
    // Section VI-E evaluates associative recurrences across s + 1 views in O(log s) depth by assigning one Team<W>
    // per chunk. In Algorithm 2, aggregate and sweep run the opposing Riccati and Kalman scans on lines 5-7. For each
    // residual on lines 9-11, foldAndSweep reuses the factored chunk transitions to propagate affine forcing offsets
    // with matrix-vector products alone.
    template <class Policy>
    struct AggregateChunks
    {
        const ScanPlan *plan;
        int level;
        Policy policy;
        template <int W>
        using Work = typename Policy::template Work<W>;

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int c, Work<W> &w) const
        {
            chunk(*plan, level, policy, team, b, c, w);
        }
        // Passing ScanPlan and Policy by reference avoids materializing thread-local stack copies when runtime level
        // loops index their internal level arrays.
        template <int W>
        SRE_HD static void chunk(const ScanPlan &plan, int level, const Policy &policy, const Team<W> &team, int b,
                                 int c, Work<W> &w)
        {
            const int begin = plan.chunkBegin(c), end = plan.chunkEnd(level, c);
            const auto items = policy.at(plan, b, level);
            auto run = w.run(), out = w.out();
            policy.load(team, items, begin, run);
            for (int i = begin + 1; i < end; ++i)
            {
                policy.load(team, items, i, w.item());
                policy.combine(team, run, w.item(), out, w);
                const auto swap = run;
                run = out;
                out = swap;
            }
            policy.store(team, policy.at(plan, b, level + 1), c, run);
        }
    };

    template <class Policy, int W, class Fields, class Value>
    SRE_HD void foldRange(const Policy &policy, const Team<W> &team, typename Policy::template Work<W> &w,
                          const Fields &items, int begin, int end, Value value)
    {
        for (int n = 0; n < end - begin; ++n)
            policy.advance(team, items, Policy::Backward ? end - 1 - n : begin + n, value, w);
    }

    template <class Policy, int W, class Fields, class Value>
    SRE_HD void sweepRange(const Policy &policy, const Team<W> &team, typename Policy::template Work<W> &w,
                           const Fields &items, int begin, int end, Value value)
    {
        for (int n = 0; n < end - begin; ++n)
        {
            const int i = Policy::Backward ? end - 1 - n : begin + n;
            policy.storeValue(team, items, i, value);
            if (n + 1 == end - begin) break;
            policy.advance(team, items, i, value, w);
        }
    }

    template <class Policy>
    struct FoldChunks
    {
        const ScanPlan *plan;
        int level;
        Policy policy;
        template <int W>
        using Work = typename Policy::template Work<W>;

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int c, Work<W> &w) const
        {
            chunk(*plan, level, policy, team, b, c, w);
        }
        template <int W>
        SRE_HD static void chunk(const ScanPlan &plan, int level, const Policy &policy, const Team<W> &team, int b,
                                 int c, Work<W> &w)
        {
            const auto value = w.value();
            policy.zero(team, value);
            foldRange(policy, team, w, policy.at(plan, b, level), plan.chunkBegin(c), plan.chunkEnd(level, c), value);
            policy.storeOffset(team, policy.at(plan, b, level + 1), c, value);
        }
    };

    template <class Policy>
    struct SweepChunks
    {
        const ScanPlan *plan;
        int level;
        Policy policy;
        template <int W>
        using Work = typename Policy::template Work<W>;

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int c, Work<W> &w) const
        {
            chunk(*plan, level, policy, team, b, c, w);
        }
        template <int W>
        SRE_HD static void chunk(const ScanPlan &plan, int level, const Policy &policy, const Team<W> &team, int b,
                                 int c, Work<W> &w)
        {
            const auto value = w.value();
            if (level == plan.levels)
            {
                policy.initial(team, b, value);
                sweepRange(policy, team, w, policy.at(plan, b, level), 0, plan.counts[level], value);
                return;
            }
            policy.loadValue(team, policy.at(plan, b, level + 1), c, value);
            sweepRange(policy, team, w, policy.at(plan, b, level), plan.chunkBegin(c), plan.chunkEnd(level, c), value);
        }
    };

    template <class Policy, int W>
    concept IsAggregatePolicy = requires(const Policy &policy, const ScanPlan &plan, const Team<W> &team,
                                         typename Policy::template Work<W> &work, const typename Policy::Fields &items,
                                         int b, int level, int i) {
        { policy.at(plan, b, level) } -> std::same_as<typename Policy::Fields>;
        policy.load(team, items, i, work.item());
        policy.combine(team, work.run(), work.item(), work.out(), work);
        policy.store(team, items, i, work.run());
    };

    SRE_MAPPED
    template <int W, IsMapping Map, class Policy>
    SRE_HD void aggregate(Map &map, const ScanLevels &levels, const Policy &policy)
        requires IsAggregatePolicy<Policy, W>
    {
        const ScanPlan &plan = levels.get();
        for (int level = 0; level < plan.levels; ++level)
            map.template items<W>(plan.counts[level + 1], AggregateChunks<Policy>{levels.device, level, policy});
    }

    template <class Policy, int W>
    concept IsSweepPolicy = requires(const Policy &policy, const ScanPlan &plan, const Team<W> &team,
                                     typename Policy::template Work<W> &work, const typename Policy::Fields &items,
                                     int b, int level, int i) {
        { Policy::Backward } -> std::convertible_to<bool>;
        { policy.at(plan, b, level) } -> std::same_as<typename Policy::Fields>;
        policy.initial(team, b, work.value());
        policy.loadValue(team, items, i, work.value());
        policy.storeValue(team, items, i, work.value());
        policy.advance(team, items, i, work.value(), work);
    };

    SRE_MAPPED
    template <int W, IsMapping Map, class Policy>
    SRE_HD void sweep(Map &map, const ScanLevels &levels, const Policy &policy)
        requires IsSweepPolicy<Policy, W>
    {
        const ScanPlan &plan = levels.get();
        map.template items<W>(1, SweepChunks<Policy>{levels.device, plan.levels, policy});
        for (int level = plan.levels - 1; level >= 0; --level)
            map.template items<W>(plan.counts[level + 1], SweepChunks<Policy>{levels.device, level, policy});
    }

    template <int W>
    SRE_HD int firstWarpLevel(const ScanPlan &plan)
    {
        int level = 0;
        while (level < plan.levels && plan.counts[level + 1] * W > kWarpLanes) ++level;
        return level;
    }

    // Coarse levels whose chunk teams all fit inside 32 lanes per problem fuse into ScanTop. A single warp per
    // problem folds those levels to the root and sweeps back down without launching separate grid kernels.
    template <class Policy, int W>
    struct ScanTop
    {
        static constexpr int TeamLanes = kWarpLanes;
        ScanLevels levels;
        int first;
        Policy policy;

        SRE_HD ScanTop from(long b) const { return {levels, first, policy.from(levels.get(), b)}; }
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void operator()(Map &map) const
        {
            const ScanPlan &plan = levels.get();
            for (int level = first; level < plan.levels; ++level)
                map.template items<W>(plan.counts[level + 1], FoldChunks<Policy>{levels.device, level, policy});
            map.template items<W>(1, SweepChunks<Policy>{levels.device, plan.levels, policy});
            for (int level = plan.levels - 1; level >= first; --level)
                map.template items<W>(plan.counts[level + 1], SweepChunks<Policy>{levels.device, level, policy});
        }
    };

    template <class Policy, int W>
    concept IsAffineSweepPolicy =
        IsSweepPolicy<Policy, W> &&
        requires(const Policy &policy, const ScanPlan &plan, const Team<W> &team,
                 typename Policy::template Work<W> &work, const typename Policy::Fields &items, int i, long b) {
            policy.zero(team, work.value());
            policy.storeOffset(team, items, i, work.value());
            { policy.from(plan, b) } -> std::same_as<Policy>;
        };

    SRE_MAPPED
    template <int W, IsMapping Map, class Policy>
    SRE_HD void foldAndSweep(Map &map, const ScanLevels &levels, const Policy &policy)
        requires IsAffineSweepPolicy<Policy, W>
    {
        const ScanPlan &plan = levels.get();
        const int first = firstWarpLevel<W>(plan);
        for (int level = 0; level < first; ++level)
            map.template items<W>(plan.counts[level + 1], FoldChunks<Policy>{levels.device, level, policy});
        map.fuse(ScanTop<Policy, W>{levels, first, policy});
        for (int level = first - 1; level >= 0; --level)
            map.template items<W>(plan.counts[level + 1], SweepChunks<Policy>{levels.device, level, policy});
    }
} // namespace sre
