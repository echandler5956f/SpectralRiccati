#pragma once

#include "sre/banded/superblock_geometry.hpp"
#include "sre/team/team.cuh"

#include <bit>

namespace sre
{
    // One subwarp or warp lane per pivot row keeps superblock matrices in shared team memory. A view-per-thread layout
    // would instead spill chain workspaces into local memory across every resident thread on the SM. Larger superblocks
    // promote to a block team padded to multiples of four states.
    template <int N, int Rho>
    inline constexpr int BandedViewTeamWidth =
        2 * N * SuperblockModes<Rho> <= kWarpLanes ? int(std::bit_ceil(unsigned(2 * N * SuperblockModes<Rho>)))
                                                   : kBlockTeamLanes;
    inline constexpr int kSuperblockPadding = 4;
    template <int W>
    inline constexpr int SuperblockPadding = Team<W>::Block ? kSuperblockPadding : 1;
} // namespace sre
