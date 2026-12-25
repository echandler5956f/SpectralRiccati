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
    // Larger systems assign one row per lane and broadcast the state through shared team memory.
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
        struct Work
        {
            static_assert(Team<W>::Width == 1 || W >= N, "a chunk's team is a thread, or a lane a row");
            static constexpr int Exchange = (N + WidestRun<Real> - 1) / WidestRun<Real> * WidestRun<Real>;
            Real y[Team<W>::Width == 1 ? N : 1];
            TeamArray<Real, Exchange, W> exchange;
            SRE_HD explicit Work(TeamArena<W> &arena) : exchange(arena) {}
            SRE_HD Real *value() { return y; }
        };

        template <int W>
        SRE_HD void advance(const Team<W> &team, const Fields &at, int i, Real *y, Work<W> &work) const
        {
            const int stride = int(at.stride);
            const auto transitions = viewItem<W, N * N>(at.transitions, stride, i);
            const auto offset = viewItem<W, N>(at.offsets, stride, i);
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
                constexpr int Run = WidestRun<Real>;
                const int r = team.lane < N ? team.lane : 0;
                Real row[N];
#pragma unroll
                for (int c = 0; c < N; ++c) row[c] = Real(transitions[Backward ? c * N + r : r * N + c]);
                Real sum = Real(offset[r]) + y[0];
                Real *value = work.exchange.data();
                if (team.lane < N) value[team.lane] = y[0];
                team.sync();
#pragma unroll
                for (int c = 0; c < N; c += Run)
                {
                    const EntryRun<Run, Real> entries = loadRun<Run>(value + c);
#pragma unroll
                    for (int u = 0; u < Run; ++u)
                        if (c + u < N) sum += row[c + u] * entries.v[u];
                }
                y[0] = sum;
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
            const auto offset = viewItem<W, N>(at.offsets, at.stride, i);
            forOwn(team, y,
                   [&](int e, Real &mine)
                   {
                       if (e < N) offset[e] = mine;
                   });
        }
        template <int W>
        SRE_HD void loadValue(const Team<W> &team, const Fields &at, int i, Real *y) const
        {
            const auto value = viewItem<W, N>(at.values, at.stride, i);
            forOwn(team, y, [&](int e, Real &mine) { mine = e < N ? Real(value[e]) : Real(0); });
        }
        template <int W>
        SRE_HD void storeValue(const Team<W> &team, const Fields &at, int i, Real *y) const
        {
            const auto value = viewItem<W, N>(at.values, at.stride, i);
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
            if constexpr (Team<W>::Width == 1)
            {
#pragma unroll
                for (int e = 0; e < N; ++e) f(e, y[e]);
            }
            else f(team.lane, y[0]);
        }
    };

    inline constexpr int kThreadChainStates = 4;
    template <int N>
    inline constexpr int AffineChainWidth = N <= kThreadChainStates ? 1
                                            : N <= 8                ? 8
                                            : N <= 16               ? 16
                                                                    : 32;
} // namespace sre
