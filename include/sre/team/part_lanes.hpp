#pragma once

#include "sre/runtime/host_device.hpp"
#include "sre/team/team.cuh"

namespace sre
{
    // PartLanes assigns a power-of-two sub-warp group to an item made of independent additive parts. It widens to one
    // lane per part when the GPU has free residency and narrows when warps would queue. Packing each problem's active
    // teams into its leading threads keeps single-part problems consolidated in full 32-lane warps.
    struct PartLanes
    {
        int lane, width;
        unsigned mask;
    };

    SRE_HD int widestPartTeam(long items, long lanes)
    {
        int width = kWarpLanes;
        while (width > 1 && items * width > lanes) width /= 2;
        return width;
    }

    SRE_HD int partTeamWidth(int parts, int widest)
    {
        int width = 1;
        while (width < parts && width < widest) width *= 2;
        return width;
    }
} // namespace sre
