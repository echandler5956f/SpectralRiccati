#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/team/team.cuh"

namespace sre
{
#ifdef __CUDA_ARCH__
    template <int W>
    __device__ float teamShuffle(const Team<W> &team, float x, int lane)
    {
        return __shfl_sync(team.mask, x, lane, W);
    }
    template <int W>
    __device__ double teamShuffle(const Team<W> &team, double x, int lane)
    {
        return __shfl_sync(team.mask, x, lane, W);
    }
    template <int W>
    __device__ DoubleFloat teamShuffle(const Team<W> &team, DoubleFloat x, int lane)
    {
        return DoubleFloat::fromParts(teamShuffle(team, x.hi, lane), teamShuffle(team, x.lo, lane));
    }

    template <int W>
    __device__ unsigned long long teamMax(const Team<W> &team, unsigned long long x)
    {
        if constexpr (W == kWarpLanes)
        {
            const unsigned high = warpMax(team.mask, unsigned(x >> 32));
            return static_cast<unsigned long long>(high) << 32 |
                   warpMax(team.mask, unsigned(x >> 32) == high ? unsigned(x) : 0u);
        }
        else return team.reduce(x, [](unsigned long long a, unsigned long long b) { return a > b ? a : b; });
    }

    template <int W>
    __device__ int teamFirstLargest(const Team<W> &team, unsigned key)
    {
        if constexpr (W == kWarpLanes) return __ffs(__ballot_sync(team.mask, key == warpMax(team.mask, key))) - 1;
        else
        {
            const unsigned long long ranked = static_cast<unsigned long long>(key) << 32 | unsigned(W - 1 - team.lane);
            return W - 1 - int(unsigned(teamMax(team, ranked)));
        }
    }

    template <int W>
    __device__ int teamLargest(const Team<W> &team, float x, bool offer)
    {
        return teamFirstLargest(team, offer ? __float_as_uint(fabsf(x)) + 1u : 0u);
    }
    template <int W>
    __device__ int teamLargest(const Team<W> &team, double x, bool offer)
    {
        // Adding 2^32 to the IEEE-754 magnitude bits ranks every participating lane, including exact zeros, above
        // excluded lanes in one integer max reduction.
        constexpr unsigned long long kOffered = 1ull << 32;
        const unsigned long long key = offer ? __double_as_longlong(fabs(x)) + kOffered : 0ull;
        return teamFirstLargest(team, key == teamMax(team, key));
    }
    template <int W>
    __device__ int teamLargest(const Team<W> &team, DoubleFloat x, bool offer)
    {
        return teamLargest(team, x.hi, offer);
    }
#endif
} // namespace sre
