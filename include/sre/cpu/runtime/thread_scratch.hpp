#pragma once

#include "sre/cpu/runtime/host_arrays.hpp"

#include <cstddef>

namespace sre::cpu
{
    // Each worker reuses a thread-local scratch arena padded by 64 trailing bytes so whole-register SIMD loads at the
    // end of a tile never read past the allocation.
    inline char *threadScratch(std::size_t bytes)
    {
        constexpr std::size_t kOverrun = 64;
        thread_local PageMemory memory;
        thread_local std::size_t capacity = 0;
        if (bytes + kOverrun > capacity) memory = pageMemory(capacity = 2 * (bytes + kOverrun));
        return memory.get();
    }
} // namespace sre::cpu
