#pragma once

#include "sre/team/team.cuh"

#include <algorithm>
#include <bit>
#include <type_traits>

namespace sre
{
    constexpr int laneTeamWidth(int rows) { return std::min(int(std::bit_ceil(unsigned(rows))), kBlockTeamLanes); }

    // Small FP64 systems with 2N <= 8 run one thread per view to avoid shuffle traffic on scarce FP64 units. Up to
    // N = 32 states, wider or single-precision systems assign up to one warp per view. Beyond 32 states, block teams
    // scale from 2N lanes in FP32 and 4N in FP64 up to 512 lanes so each lane's matrix strip fits in registers.
    template <int N, class Real>
    inline constexpr int TeamWidthFor =
        std::is_same_v<Real, double> && 2 * N <= 8
            ? 1
            : (N <= kWarpLanes ? std::min(laneTeamWidth(2 * N), kWarpLanes)
                               : laneTeamWidth(2 * N * int(sizeof(Real) / sizeof(float))));
} // namespace sre
