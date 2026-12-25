#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    // Teams of one problem add to its counts concurrently on either backend. Two's-complement addition on unsigned long
    // long implements signed 64-bit atomic accumulation.
    SRE_HD void addShared(int *count, int x)
    {
#ifdef __CUDA_ARCH__
        atomicAdd(count, x);
#else
        __atomic_fetch_add(count, x, __ATOMIC_RELAXED);
#endif
    }
    SRE_HD void addShared(long long *count, long long x)
    {
#ifdef __CUDA_ARCH__
        atomicAdd(reinterpret_cast<unsigned long long *>(count), x);
#else
        __atomic_fetch_add(count, x, __ATOMIC_RELAXED);
#endif
    }
} // namespace sre
