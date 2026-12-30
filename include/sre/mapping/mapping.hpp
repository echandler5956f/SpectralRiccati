#pragma once

#include "sre/legendre/dense_product_tables.hpp"

#include <concepts>

namespace sre
{
    struct AnyPhase
    {
    };

    // Any solver phase constrained by IsMapping executes unchanged under GridMapping, TeamMapping, TeamWorkspace,
    // LaunchRecorder, and CpuMapping. Inside a multi-block cluster team, items runs on rank 0 while spreadItems,
    // lightItems, and partItems distribute work across all ranks, with lightItems halving team width when total lanes
    // exceed cluster capacity.
    template <class Map>
    concept IsMapping = requires(Map &map, const AnyPhase &phase, const typename Map::Condition &condition,
                                 const int *flags, const double *in, double *out) {
        { map.condition(flags) } -> std::same_as<typename Map::Condition>;
        map.template items<1>(1L, phase);
        map.template spreadItems<1>(1L, phase);
        map.template lightItems<1>(1L, phase);
        map.partItems(1L, 1, phase);
        map.threads(1L, phase);
        map.control(phase, condition);
        map.vote(condition);
        map.loop(condition, phase);
        map.branch(condition, phase);
        map.repeat(1, condition, phase);
        map.join(map.fork(phase));
        map.transform(Product::Synthesis, in, out, 1);
        map.fuse(phase);
    };
} // namespace sre
