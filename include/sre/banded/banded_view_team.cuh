#pragma once

#include "sre/banded/superblock_geometry.hpp"
#include "sre/team/team_width.hpp"

namespace sre
{
    // Superblock condensation pivots on blocks of N * SuperblockModes<Rho> rows. Assigning at least two lanes per
    // pivot row keeps each lane's inverse strip in registers rather than spilling workspace into local memory.
    template <int N, int Rho>
    inline constexpr int BandedViewTeamWidth = laneTeamWidth(2 * N * SuperblockModes<Rho>);
} // namespace sre
