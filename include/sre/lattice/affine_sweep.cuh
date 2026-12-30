#pragma once

#include "sre/lattice/scan_policies.cuh"
#include "sre/runtime/entry_runs.hpp"
#include "sre/scan/scan_plan.hpp"
#include "sre/team/field_products.cuh"
#include "sre/team/team.cuh"
#include "sre/team/team_fields.cuh"
#include "sre/team/tile_entries.cuh"

namespace sre
{
    // AffineSweep runs the backward gradient and forward state recurrences of Algorithm 2 using transition increments.
    // Systems with at most four states keep the entire vector in registers on a single thread.
    // Larger systems distribute rows cyclically across a warp segment and broadcast the state through shared team
    // memory.
    // Vectorized arena loads avoid N serial warp shuffles per step.
    template <class Real, int N, bool Back>
    struct AffineSweep
    {
        static constexpr bool Backward = Back;
        TransitionProducts<Real, N> products;
        LeveledFields<FieldReal<Real>> offsets;
        LeveledFields<FieldReal<Real>> values;

        SRE_HD AffineSweep from(const ScanPlan &plan, long b) const
        {
            return {products.from(plan, b), offsets.from(plan, b), values.from(plan, b)};
        }

        struct Fields
        {
            FieldReal<Real> *transitions, *offsets, *values;
            long stride;
        };
        SRE_HD Fields at(const ScanPlan &plan, int b, int level) const
        {
            long stride;
            FieldReal<Real> *transition = products.transitions.view(plan, b, level, stride);
            return {transition, offsets.view(plan, b, level, stride), values.view(plan, b, level, stride), stride};
        }

        template <int W>
        static constexpr int HeldRows = (N + Team<W>::Width - 1) / Team<W>::Width;

        template <int W>
        struct Work
        {
            static constexpr int Exchange = (N + WidestRun<Real> - 1) / WidestRun<Real> * WidestRun<Real>;
            Real y[HeldRows<W>];
            TeamArray<Real, Exchange, W> exchange;
            SRE_HD explicit Work(TeamArena<W> &arena) : exchange(arena) {}
            SRE_HD Real *value() { return y; }
        };

        template <int W>
        SRE_HD void advance(const Team<W> &team, const Fields &at, int i, Real *y, Work<W> &work) const
        {
            const int stride = int(at.stride);
            const auto transitions = viewItem<W, N * N, ViewLayoutFor<N>>(at.transitions, stride, i);
            const auto offset = viewItem<W, N, ViewLayoutFor<N>>(at.offsets, stride, i);
            if constexpr (Team<W>::Width == 1)
            {
                Real entries[N];
                const Tile<Real, N, 1> value{y}, next{entries};
                teamLoad(team, offset, next);
                teamForEntriesInPass(team, [](auto &sum, const auto &x) { sum += x; }, next, value);
                teamAdd(team, next, transposeIf<Backward>(fieldMatrix<N, N>(transitions)) * value);
                teamCopy(team, value, next);
            }
            else
            {
                // Staging at most 32 transition entries per lane per pass bounds register pressure across held rows.
                constexpr int Run = WidestRun<Real>, Held = HeldRows<W>, Batch = kWarpLanes / Held / Run * Run;
                Real *value = work.exchange.data();
                Real sum[Held], entries[Held][Batch];
                auto row = [&](int h) { return team.lane + h * W < N ? team.lane + h * W : 0; };
                auto loadColumns = [&](int first)
                {
#pragma unroll
                    for (int h = 0; h < Held; ++h)
#pragma unroll
                        for (int c = first; c < first + Batch && c < N; ++c)
                            entries[h][c - first] = Real(transitions[Backward ? c * N + row(h) : row(h) * N + c]);
                };
                loadColumns(0);
#pragma unroll
                for (int h = 0; h < Held; ++h) sum[h] = Real(offset[row(h)]) + y[h];
                forOwn(team, y,
                       [&](int e, Real &mine)
                       {
                           if (e < N) value[e] = mine;
                       });
                team.sync();
#pragma unroll
                for (int first = 0; first < N; first += Batch)
                {
                    if (first > 0) loadColumns(first);
#pragma unroll
                    for (int c = first; c < first + Batch && c < N; c += Run)
                    {
                        const EntryRun<Run, Real> x = loadRun<Run>(value + c);
#pragma unroll
                        for (int u = 0; u < Run; ++u)
#pragma unroll
                            for (int h = 0; h < Held; ++h)
                                if (c + u < N) sum[h] += entries[h][c + u - first] * x.v[u];
                    }
                }
#pragma unroll
                for (int h = 0; h < Held; ++h) y[h] = sum[h];
            }
        }
        template <int W>
        SRE_HD void zero(const Team<W> &team, Real *y) const
        {
            forOwn(team, y, [&](int, Real &mine) { mine = Real(0); });
        }
        template <int W>
        SRE_HD void initial(const Team<W> &team, int, Real *y) const
        {
            zero(team, y);
        }
        template <int W>
        SRE_HD void storeOffset(const Team<W> &team, const Fields &at, int i, Real *y) const
        {
            const auto offset = viewItem<W, N, ViewLayoutFor<N>>(at.offsets, at.stride, i);
            forOwn(team, y,
                   [&](int e, Real &mine)
                   {
                       if (e < N) offset[e] = mine;
                   });
        }
        template <int W>
        SRE_HD void loadValue(const Team<W> &team, const Fields &at, int i, Real *y) const
        {
            const auto value = viewItem<W, N, ViewLayoutFor<N>>(at.values, at.stride, i);
            forOwn(team, y, [&](int e, Real &mine) { mine = e < N ? Real(value[e]) : Real(0); });
        }
        template <int W>
        SRE_HD void storeValue(const Team<W> &team, const Fields &at, int i, Real *y) const
        {
            const auto value = viewItem<W, N, ViewLayoutFor<N>>(at.values, at.stride, i);
            forOwn(team, y,
                   [&](int e, Real &mine)
                   {
                       if (e < N) value[e] = mine;
                   });
        }

    private:
        template <int W, class F>
        SRE_HD static void forOwn(const Team<W> &team, Real *y, F &&f)
        {
#pragma unroll
            for (int h = 0; h < HeldRows<W>; ++h) f(team.lane + h * Team<W>::Width, y[h]);
        }
    };

    inline constexpr int kThreadSweepStates = 4;
    template <int N>
    inline constexpr int AffineSweepWidth = N <= kThreadSweepStates ? 1
                                            : N <= 8                ? 8
                                            : N <= 16               ? 16
                                                                    : 32;
} // namespace sre
