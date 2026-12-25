#pragma once

#include <algorithm>

namespace birkhoff
{
    inline constexpr int BlockThreads = 256;

    inline int gridFor(long count) { return int(std::min<long>((count + BlockThreads - 1) / BlockThreads, 65535)); }
} // namespace birkhoff
