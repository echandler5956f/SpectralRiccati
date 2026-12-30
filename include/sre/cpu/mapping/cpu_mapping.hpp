#pragma once

#include "sre/cpu/mapping/node_loops.hpp"
#include "sre/cpu/mapping/row_transform.hpp"
#include "sre/cpu/runtime/thread_scratch.hpp"
#include "sre/cpu/runtime/thread_team.hpp"
#include "sre/cpu/team/vector_fields.hpp"
#include "sre/cpu/team/vector_norms.hpp"
#include "sre/cpu/team/vector_team.hpp"
#include "sre/legendre/dense_product_tables.hpp"
#include "sre/runtime/batch_mask.hpp"
#include "sre/team/part_lanes.hpp"
#include "sre/team/team.cuh"

#include <algorithm>
#include <utility>

namespace sre::cpu
{
    template <class F>
    void runItem(const F &f, int b, int item)
    {
        TeamArena<kVectorThread> arena{threadScratch(teamBytes<kVectorThread, F>())};
        typename F::template Work<kVectorThread> work(arena);
        f(Team<kVectorThread>{0}, b, item, work);
    }

    // CpuMapping executes the solver phases of a single problem using SIMD vector-register teams
    // (Team<kVectorThread>). When a ThreadTeam is attached, spreadItems distributes heavy work across worker threads.
    // As in TeamMapping, a control phase that clears the innermost loop condition disables subsequent phases until the
    // loop body exits.
    class CpuMapping
    {
    public:
        using Condition = BatchMask;
        struct Fork
        {
            ThreadTeam *team = nullptr;
        };

        CpuMapping(RowTransform &transform, ThreadTeam *team) : transform_(transform), team_(team) {}

        Condition condition(const int *flags, int keep = 1) const { return {flags, keep}; }

        template <int W, class F>
        void items(long count, const F &f)
        {
            if (!enabled_) return;
            for (long item = 0; item < count; ++item) runItem(f, 0, int(item));
        }
        template <int W, class F>
        void spreadItems(long count, const F &f)
        {
            if (!enabled_) return;
            if (!team_) return items<W>(count, f);
            // Nodal fields store consecutive stages side by side, so grouping eight nodes per task prevents false
            // sharing across 64-byte cache lines, whereas each PerView item occupies its own contiguous block.
            constexpr long Together = requires { F::PerView; } ? 1 : 64 / sizeof(double);
            team_->run((count + Together - 1) / Together,
                       [&](int, int group)
                       {
                           const long end = std::min(count, (group + 1L) * Together);
                           for (long item = long(group) * Together; item < end; ++item) runItem(f, 0, int(item));
                       });
        }
        template <int W, class F>
        void lightItems(long count, const F &f)
        {
            if constexpr (HasNodeLoop<F>) threads(count, f);
            else items<W>(count, f);
        }
        template <class F>
        void partItems(long count, int, const F &f)
        {
            if (!enabled_) return;
            for (long item = 0; item < count; ++item) f(PartLanes{0, 1, 1u}, 0, int(item));
        }
        template <class F>
        void threads(long count, const F &f)
        {
            if (!enabled_) return;
            if constexpr (HasNodeLoop<F>) runAcrossNodes(f);
            else
                for (long e = 0; e < count; ++e) f(0, int(e));
        }
        template <class F, class... Conditions>
        void control(const F &f, const Conditions &...)
        {
            if (!enabled_) return;
            f(0);
            enabled_ = innermost_.keeps(0);
        }
        template <class... Conditions>
        void vote(const Conditions &...)
        {
        }

        template <class Body>
        void loop(const Condition &condition, Body &&body)
        {
            const Condition outer = enter(condition);
            for (; enabled_; enabled_ = condition.keeps(0)) body();
            leave(outer);
        }
        template <class Body>
        void branch(const Condition &condition, Body &&body)
        {
            const Condition outer = enter(condition);
            if (enabled_) body();
            leave(outer);
        }
        template <class Body>
        void repeat(int count, const Condition &condition, Body &&body)
        {
            const Condition outer = enter(condition);
            for (int j = 0; j < count && enabled_; ++j, enabled_ = condition.keeps(0)) body(j);
            leave(outer);
        }
        template <class Body>
        Fork fork(Body &&body)
        {
            if (team_) team_->startSideTask(body);
            else body();
            return {team_};
        }
        void join(Fork fork)
        {
            if (fork.team) fork.team->finishSideTask();
        }

        template <class Field>
        void transform(Product product, const Field *in, Field *out, int fields)
        {
            if (enabled_) transform_.product(product, in, out, fields);
        }
        template <class Program>
        void fuse(const Program &program)
        {
            program(*this);
        }

    private:
        Condition enter(const Condition &condition)
        {
            enabled_ = condition.keeps(0);
            return std::exchange(innermost_, condition);
        }
        void leave(const Condition &outer)
        {
            innermost_ = outer;
            enabled_ = outer.keeps(0);
        }

        RowTransform &transform_;
        ThreadTeam *team_;
        Condition innermost_ = {};
        bool enabled_ = true;
    };
} // namespace sre::cpu
