#pragma once

#include "sre/mapping/control_kernels.cuh"
#include "sre/mapping/fused_launcher.cuh"
#include "sre/mapping/grid_launches.cuh"
#include "sre/mapping/team_mapping.cuh"
#include "sre/mapping/team_workspace.hpp"
#include "sre/team/part_lanes.cuh"
#include "sre/team/part_launcher.cuh"
#include "sre/team/team_launch.cuh"

namespace sre
{
    template <class Program>
    const FusedLauncher &fusedLauncher()
    {
        static const FusedLauncher launcher((const void *)problemTeamsKernel<Program>, TeamLanesOf<Program>);
        return launcher;
    }

    // The grid regime serves large state dimensions and single-problem solves that need every SM concurrently.
    class GridMapping : public GridLaunches
    {
    public:
        using GridLaunches::GridLaunches;

        template <int W, class F>
        void items(long per_problem, const F &f)
        {
            launchItems(teamLauncher<W, F>(), widerLauncher<W, F>(), per_problem, &f);
        }
        template <int W, class F>
        void lightItems(long per_problem, const F &f)
        {
            items<W>(per_problem, f);
        }
        template <int W, class F>
        void spreadItems(long per_problem, const F &f)
        {
            items<W>(per_problem, f);
        }

        template <class F>
        void partItems(long per_problem, int parts, const F &f)
        {
            static const PartLauncher launcher((const void *)partItemsKernel<F>);
            launchParts(launcher, per_problem, parts, &f);
        }

        template <class F>
        void threads(long per_problem, const F &f)
        {
            launchThreads((const void *)threadsKernel<F>, per_problem, &f);
        }

        template <class F, class... Conditions>
        void control(const F &f, const Conditions &...conditions)
        {
            launchControl((const void *)controlKernel<F, int(sizeof...(Conditions))>, &f, {conditions...});
        }
        template <class... Conditions>
        void vote(const Conditions &...conditions)
        {
            control(NoControl{}, conditions...);
        }

        template <class Program>
        void problems(const Program &program)
        {
            if constexpr (TeamLanesOf<Program> > 0)
                if (problemsFitInBlocks() && fusesProblems(fusedLauncher<Program>())) return fuse(program);
            program(*this);
        }

        template <class Program>
        void fuse(const Program &program)
        {
            launchFused(fusedLauncher<Program>(), fusedRequirements(program, get_transform().get_dense_tables()),
                        &program);
        }

    private:
        template <int W, class F>
        static const TeamLauncher *widerLauncher()
        {
            if constexpr (WiderTeam<W> > 0)
                if (deviceHasClusters()) return &teamLauncher<WiderTeam<W>, F>();
            return nullptr;
        }
    };
} // namespace sre
