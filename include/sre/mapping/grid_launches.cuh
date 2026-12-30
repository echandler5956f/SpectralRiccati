#pragma once

#include "sre/legendre/legendre_transform.hpp"
#include "sre/mapping/condition_nodes.hpp"
#include "sre/mapping/control_kernels.cuh"
#include "sre/mapping/fused_launcher.cuh"
#include "sre/runtime/batch_mask.hpp"
#include "sre/runtime/cuda_check.hpp"
#include "sre/runtime/device_buffer.hpp"
#include "sre/runtime/launch.hpp"
#include "sre/runtime/side_stream.hpp"
#include "sre/team/part_launcher.cuh"
#include "sre/team/team_launcher.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <vector>

namespace sre
{
    // Scalar-thread phases leave most lanes of a fused problem block idle. Fused solves therefore switch them to grid
    // launches past four waves while keeping warp-team programs fused at any batch.
    inline constexpr int kTeamPasses = 4;

    // GridLaunches lowers each solver phase to a device-wide kernel launch and captures iterative loops and branches
    // as device-driven CUDA Graph conditional nodes. Taking kernels as handles lets GridMapping and the solvers
    // compiled at run time share every launch decision.
    class GridLaunches
    {
    public:
        struct Condition
        {
            BatchMask mask;
            int uses;
        };
        struct Fork
        {
            int side;
        };

        GridLaunches(int batch, const LegendreTransform &transform)
            : batch_(batch), transform_(transform), transform_workspace_(transform.get_workspace_bytes())
        {
        }
        GridLaunches(const GridLaunches &) = delete;
        GridLaunches &operator=(const GridLaunches &) = delete;

        int get_batch() const { return batch_; }
        const LegendreTransform &get_transform() const { return transform_; }
        cudaStream_t get_stream() const { return streams_.back(); }
        BatchMask get_mask() const { return masks_.back(); }

        template <class Body>
        void on(cudaStream_t stream, BatchMask mask, Body &&body)
        {
            streams_.push_back(stream);
            masks_.push_back(mask);
            body();
            masks_.pop_back();
            streams_.pop_back();
            if (streams_.empty()) nodes_.commit();
        }

        void launchItems(const TeamLauncher &launcher, const TeamLauncher *wider, long per_problem, const void *phase)
        {
            const BatchItems items = itemsOf(per_problem);
            const TeamLauncher &chosen = wider && items.count <= wider->get_slots() ? *wider : launcher;
            chosen.launchOver(items, phase, workspace(&chosen, chosen.workspaceBytes()), get_stream());
        }
        void launchParts(const PartLauncher &launcher, long per_problem, int parts, const void *phase)
        {
            launcher.launch(itemsOf(per_problem), parts, phase, get_stream());
        }
        void launchThreads(const void *kernel, long per_problem, const void *phase)
        {
            BatchItems entries = itemsOf(per_problem);
            void *arguments[] = {&entries, const_cast<void *>(phase)};
            launch(kernel, blocksFor(entries.count), kThreadsPerBlock, arguments);
        }
        void launchControl(const void *kernel, const void *phase, const std::vector<Condition> &conditions)
        {
            std::vector<Vote> votes;
            for (const Condition &c : conditions) votes.push_back({c.mask, nodes_.usesOf(c.uses)});
            votes.resize(std::max<std::size_t>(votes.size(), 1));
            int batch = batch_;
            BatchMask mask = get_mask();
            void *arguments[] = {&batch, &mask, const_cast<void *>(phase), votes.data()};
            launch(kernel, 1, kControlThreads, arguments);
        }
        // Single-problem solves stay on the grid so all SMs cooperate on one horizon, completing the Section VIII-B
        // quadrotor step in 0.75 ms versus 2.6 ms inside one block. Batched subprograms fuse into per-problem teams
        // when the dense Legendre tables fit in L1 alongside the shared-memory carveout and scalar phases finish
        // within kTeamPasses waves.
        bool problemsFitInBlocks() const
        {
            const DenseProductTables tables = transform_.get_dense_tables();
            return batch_ > 1 && tables.stages > 0 &&
                   tables.viewsBytes() + tables.analysisBytes() + tables.synthesisBytes() + kTeamCarveoutBytes <=
                       kBlockPoolBytes;
        }
        bool fusesProblems(const FusedLauncher &launcher) const
        {
            return launcher.get_lanes() < kBlockTeamLanes || batch_ <= kTeamPasses * launcher.get_blocks();
        }
        void launchFused(const FusedLauncher &launcher, const FusedRequirements &requirements, const void *program)
        {
            char *memory = workspace(&launcher, launcher.workspaceBytes(batch_, requirements));
            launcher.launch(program, requirements, batch_, get_mask(), transform_.get_dense_tables(), memory,
                            get_stream());
        }

        Condition condition(const int *flags, int keep = 1) { return {BatchMask{flags, keep}, nodes_.add()}; }
        template <class Body>
        void loop(const Condition &c, Body &&body)
        {
            conditional(c, cudaGraphCondTypeWhile, body);
        }
        template <class Body>
        void branch(const Condition &c, Body &&body)
        {
            conditional(c, cudaGraphCondTypeIf, body);
        }
        template <class Body>
        void repeat(int count, const Condition &c, Body &&body)
        {
            for (int j = 0; j < count; ++j) branch(c, [&] { body(j); });
        }

        template <class Body>
        Fork fork(Body &&body)
        {
            forks_.push_back(std::make_unique<SideStream>());
            forks_.back()->branch(get_stream(), [&](cudaStream_t side) { on(side, get_mask(), body); });
            return {int(forks_.size()) - 1};
        }
        void join(Fork fork) { forks_[fork.side]->join(get_stream()); }

        template <class Field>
        void transform(Product product, const Field *in, Field *out, int fields)
        {
            transform_.product(product, in, out, BatchItems{long(batch_) * fields, fields, get_mask()},
                               transform_workspace_.data(), get_stream());
        }

    private:
        BatchItems itemsOf(long per_problem) const { return {batch_ * per_problem, per_problem, get_mask()}; }

        void launch(const void *kernel, unsigned blocks, int threads, void **arguments)
        {
            cudaLaunchConfig_t config = {};
            config.gridDim = dim3(blocks);
            config.blockDim = dim3(threads);
            config.stream = get_stream();
            SRE_CUDA(cudaLaunchKernelExC(&config, kernel, arguments));
        }

        template <class Body>
        void conditional(const Condition &c, cudaGraphConditionalNodeType type, Body &&body)
        {
            nodes_.record(get_stream(), c.uses, type, [&](cudaStream_t inner) { on(inner, c.mask, body); });
        }

        char *workspace(const void *launcher, std::size_t bytes)
        {
            if (bytes == 0) return nullptr;
            DeviceBuffer<char> &buffer = workspaces_[launcher];
            if (buffer.size() < bytes) buffer = DeviceBuffer<char>(bytes);
            return buffer.data();
        }

        long batch_;
        const LegendreTransform &transform_;
        DeviceBuffer<char> transform_workspace_;
        std::vector<cudaStream_t> streams_;
        std::vector<BatchMask> masks_;
        ConditionNodes nodes_;
        std::vector<std::unique_ptr<SideStream>> forks_;
        std::map<const void *, DeviceBuffer<char>> workspaces_;
    };
} // namespace sre
