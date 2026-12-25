#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    struct BatchMask
    {
        const int *flags = nullptr;
        int keep = 1;

        SRE_HD bool keeps(long problem) const { return !flags || flags[problem] == keep; }
        // Short-circuiting before the 64-bit division avoids an integer divide costlier than streaming kernel bodies.
        SRE_HD bool keepsItem(long item, long per_problem) const { return !flags || flags[item / per_problem] == keep; }
    };

    struct BatchItems
    {
        long count;
        long per_problem = 1;
        BatchMask mask = {};

        SRE_HD bool skips(long item) const { return item >= count || !mask.keepsItem(item, per_problem); }
    };
} // namespace sre
