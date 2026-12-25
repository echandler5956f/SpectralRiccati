#include "launch_replay.hpp"

#include <stdexcept>
#include <utility>

namespace sre
{
    namespace
    {
        std::string templated(const char *kernel, int size, const std::string &type)
        {
            return std::string(kernel) + "<" + std::to_string(size) + ", " + type + ">";
        }
        std::string itemsKernel(int width, const std::string &type)
        {
            return templated("sre::teamItemsKernel", width, type);
        }
        std::string slotsKernel(int width, const std::string &type)
        {
            return templated("sre::teamSlotsKernel", width, type);
        }
        std::string partsKernel(const std::string &type) { return "sre::partItemsKernel<" + type + ">"; }
        std::string threadsKernelOf(const std::string &type) { return "sre::threadsKernel<" + type + ">"; }
        std::string controlKernelOf(const std::string &type, int votes)
        {
            return "sre::controlKernel<" + type + ", " + std::to_string(votes) + ">";
        }
        std::string fusedKernel(const std::string &type) { return "sre::problemTeamsKernel<" + type + ">"; }
    } // namespace

    // Entry 0 records the entire solve as one block-fused kernel, followed by the equivalent sequence of grid-level
    // phase launches. Because the fused kernel dominates NVRTC build time, it compiles only when batch fusion applies.
    LaunchReplay::LaunchReplay(std::unique_ptr<const LaunchRecord> record, ProblemKernels &kernels,
                               const GridLaunches &grid, bool fused_batches)
        : record_(std::move(record)), kernels_(kernels)
    {
        if (record_->overflowed) throw std::length_error("the solver launches more phases than a LaunchRecord holds");
        const RecordedFused &whole = record_->entries[0].fused;
        if (fused_batches && whole.lanes > 0 && grid.problemsFitInBlocks())
        {
            prepare(0, 1, kernels);
            fuses_problems_ = grid.fusesProblems(fused_launchers_.at(fusedKernel(typeOf(whole.phase))));
        }
        if (!fuses_problems_) prepare(1, record_->entry_count, kernels);
    }

    void LaunchReplay::prepare(int first, int last, ProblemKernels &kernels)
    {
        std::vector<std::string> expressions;
        for (int e = first; e < last; ++e)
            for (std::string &expression : kernelsOf(record_->entries[e])) expressions.push_back(std::move(expression));
        kernels.require(expressions);
        for (int e = first; e < last; ++e) addLauncher(record_->entries[e]);
    }

    std::string LaunchReplay::typeOf(const RecordedPhase &phase) const
    {
        const std::string signature = record_->type_names[phase.type], parameter = "F = ";
        const std::size_t begin = signature.find(parameter) + parameter.size();
        return signature.substr(begin, signature.rfind(']') - begin);
    }

    std::vector<std::string> LaunchReplay::kernelsOf(const LaunchEntry &entry) const
    {
        switch (entry.kind)
        {
        case LaunchKind::Items:
        {
            const RecordedItems &items = entry.items;
            const std::string type = typeOf(items.phase);
            std::vector<std::string> kernels{slotsKernel(items.width, type)};
            if (!TeamShape{items.width}.block()) kernels.push_back(itemsKernel(items.width, type));
            if (items.wider_width > 0 && deviceHasClusters()) kernels.push_back(slotsKernel(items.wider_width, type));
            return kernels;
        }
        case LaunchKind::Parts:
            return {partsKernel(typeOf(entry.parts.phase))};
        case LaunchKind::Threads:
            return {threadsKernelOf(typeOf(entry.threads.phase))};
        case LaunchKind::Control:
            return {controlKernelOf(typeOf(entry.control.phase), entry.control.votes)};
        case LaunchKind::Fused:
        case LaunchKind::Problems:
            return {fusedKernel(typeOf(entry.fused.phase))};
        default:
            return {};
        }
    }

    void LaunchReplay::addLauncher(const LaunchEntry &entry)
    {
        const auto addTeams = [&](int width, unsigned long bytes, const std::string &type)
        {
            const std::string slots = slotsKernel(width, type);
            if (team_launchers_.contains(slots)) return;
            const void *shared_arenas = TeamShape{width}.block() ? nullptr : kernels_.get(itemsKernel(width, type));
            team_launchers_.emplace(slots, TeamLauncher({shared_arenas, kernels_.get(slots)}, width, bytes));
        };
        if (entry.kind == LaunchKind::Items)
        {
            const RecordedItems &items = entry.items;
            const std::string type = typeOf(items.phase);
            addTeams(items.width, items.bytes, type);
            if (items.wider_width > 0 && deviceHasClusters()) addTeams(items.wider_width, items.wider_bytes, type);
        }
        else if (entry.kind == LaunchKind::Parts)
        {
            const std::string kernel = partsKernel(typeOf(entry.parts.phase));
            part_launchers_.try_emplace(kernel, kernels_.get(kernel));
        }
        else if (entry.kind == LaunchKind::Fused || entry.kind == LaunchKind::Problems)
        {
            const std::string kernel = fusedKernel(typeOf(entry.fused.phase));
            fused_launchers_.try_emplace(kernel, kernels_.get(kernel), entry.fused.lanes);
        }
    }

    void LaunchReplay::play(GridLaunches &grid) const
    {
        const LaunchEntry &whole = record_->entries[0];
        Scopes scopes;
        if (fuses_problems_) launch(grid, scopes, whole);
        else playScope(grid, scopes, 1);
    }

    int LaunchReplay::playScope(GridLaunches &grid, Scopes &scopes, int at) const
    {
        for (; at < record_->entry_count && record_->entries[at].kind != LaunchKind::End; ++at)
        {
            const LaunchEntry &entry = record_->entries[at];
            const auto body = [&] { at = playScope(grid, scopes, at + 1); };
            switch (entry.kind)
            {
            case LaunchKind::Condition:
                scopes.conditions.push_back(grid.condition(entry.condition.flags, entry.condition.keep));
                break;
            case LaunchKind::Loop:
                grid.loop(scopes.conditions[entry.scope_condition], body);
                break;
            case LaunchKind::Branch:
                grid.branch(scopes.conditions[entry.scope_condition], body);
                break;
            case LaunchKind::Fork:
                scopes.forks.push_back(grid.fork(body));
                break;
            case LaunchKind::Join:
                grid.join(scopes.forks[entry.fork]);
                break;
            default:
                launch(grid, scopes, entry);
            }
        }
        return at;
    }

    void LaunchReplay::launch(GridLaunches &grid, const Scopes &scopes, const LaunchEntry &entry) const
    {
        switch (entry.kind)
        {
        case LaunchKind::Items:
        {
            const RecordedItems &items = entry.items;
            const std::string type = typeOf(items.phase);
            const auto wider = team_launchers_.find(slotsKernel(items.wider_width, type));
            grid.launchItems(team_launchers_.at(slotsKernel(items.width, type)),
                             wider == team_launchers_.end() ? nullptr : &wider->second, items.count,
                             bytesOf(items.phase));
            break;
        }
        case LaunchKind::Parts:
            grid.launchParts(part_launchers_.at(partsKernel(typeOf(entry.parts.phase))), entry.parts.count,
                             entry.parts.parts, bytesOf(entry.parts.phase));
            break;
        case LaunchKind::Threads:
            grid.launchThreads(kernels_.get(threadsKernelOf(typeOf(entry.threads.phase))), entry.threads.count,
                               bytesOf(entry.threads.phase));
            break;
        case LaunchKind::Control:
        {
            std::vector<GridLaunches::Condition> votes;
            for (int v = 0; v < entry.control.votes; ++v)
                votes.push_back(scopes.conditions[entry.control.conditions[v]]);
            grid.launchControl(kernels_.get(controlKernelOf(typeOf(entry.control.phase), entry.control.votes)),
                               bytesOf(entry.control.phase), votes);
            break;
        }
        case LaunchKind::Fused:
        case LaunchKind::Problems:
            grid.launchFused(fused_launchers_.at(fusedKernel(typeOf(entry.fused.phase))), entry.fused.requirements,
                             bytesOf(entry.fused.phase));
            break;
        case LaunchKind::Transform:
        {
            const RecordedTransform &product = entry.transform;
            if (product.single_precision)
                grid.transform(product.product, static_cast<const float *>(product.in),
                               static_cast<float *>(product.out), product.fields);
            else
                grid.transform(product.product, static_cast<const double *>(product.in),
                               static_cast<double *>(product.out), product.fields);
            break;
        }
        default:
            break;
        }
    }
} // namespace sre
