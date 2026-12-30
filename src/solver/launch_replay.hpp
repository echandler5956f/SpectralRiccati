#pragma once

#include "problem_kernels.hpp"

#include "sre/mapping/fused_launcher.cuh"
#include "sre/mapping/grid_launches.cuh"
#include "sre/recording/launch_record.hpp"
#include "sre/team/part_launcher.cuh"
#include "sre/team/team_launcher.cuh"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace sre
{
    // LaunchReplay takes the LaunchRecord dry-run from the device, compiles every kernel it names through
    // ProblemKernels, and plays those launches and conditional loops back through GridLaunches to capture the CUDA
    // Graph.
    class LaunchReplay
    {
    public:
        LaunchReplay(std::unique_ptr<const LaunchRecord> record, ProblemKernels &kernels, const GridLaunches &grid,
                     bool fused_batches);

        void play(GridLaunches &grid) const;

    private:
        struct Scopes
        {
            std::vector<GridLaunches::Condition> conditions;
            std::vector<GridLaunches::Fork> forks;
        };

        std::string typeOf(const RecordedPhase &phase) const;
        const void *bytesOf(const RecordedPhase &phase) const { return record_->phases + phase.offset; }
        std::vector<std::string> kernelsOf(const LaunchEntry &entry) const;
        void prepare(int first, int last, ProblemKernels &kernels);
        void addLauncher(const LaunchEntry &entry);

        int playScope(GridLaunches &grid, Scopes &scopes, int at) const;
        void launch(GridLaunches &grid, const Scopes &scopes, const LaunchEntry &entry) const;

        std::unique_ptr<const LaunchRecord> record_;
        const ProblemKernels &kernels_;
        bool fuses_problems_ = false;
        std::map<std::string, TeamLauncher> team_launchers_;
        std::map<std::string, PartLauncher> part_launchers_;
        std::map<std::string, FusedLauncher> fused_launchers_;
    };
} // namespace sre
