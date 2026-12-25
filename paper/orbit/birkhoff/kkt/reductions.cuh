#pragma once

#include "block_launch.hpp"

#include <algorithm>

namespace birkhoff
{
    inline constexpr int WarpSize = 32;
    // Fixing the partial-sum tree at 2 * BlockThreads blocks makes two-pass GPU reductions bit-reproducible.
    inline constexpr int ReductionBlocks = 2 * BlockThreads;
    inline constexpr int ReductionItemsPerThread = 4;
    inline constexpr int SharedSlots = BlockThreads / WarpSize + 1;

    inline int reductionBlocksFor(long size)
    {
        return int(std::clamp<long>(size / (BlockThreads * ReductionItemsPerThread), 1, ReductionBlocks));
    }

    __device__ inline double warpSum(double value)
    {
        for (int offset = WarpSize / 2; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffffu, value, offset);
        return value;
    }

    __device__ inline double blockSum(double value, double *shared)
    {
        const int warp = threadIdx.x / WarpSize, lane = threadIdx.x % WarpSize;
        value = warpSum(value);
        if (lane == 0) shared[warp] = value;
        __syncthreads();
        if (warp == 0)
        {
            value = warpSum(lane < BlockThreads / WarpSize ? shared[lane] : 0.0);
            if (lane == 0) shared[SharedSlots - 1] = value;
        }
        __syncthreads();
        const double sum = shared[SharedSlots - 1];
        __syncthreads();
        return sum;
    }

    __device__ inline double sumPartials(const double *partials, int count, double *shared)
    {
        double value = 0.0;
        for (int i = threadIdx.x; i < count; i += BlockThreads) value += partials[i];
        return blockSum(value, shared);
    }

    __global__ inline void dotPartials(const double *a, const double *b, long n, double *partials)
    {
        __shared__ double shared[SharedSlots];
        double sum = 0.0;
        for (long i = long(blockIdx.x) * BlockThreads + threadIdx.x; i < n; i += long(gridDim.x) * BlockThreads)
            sum += a[i] * b[i];
        sum = blockSum(sum, shared);
        if (threadIdx.x == 0) partials[blockIdx.x] = sum;
    }

    __global__ inline void finishNorm(const double *partials, int count, double *out)
    {
        __shared__ double shared[SharedSlots];
        const double sum = sumPartials(partials, count, shared);
        if (threadIdx.x == 0) *out = sqrt(sum);
    }

    __global__ inline void orthogonalizeStep(double *w, const double *b, const double *next, long n,
                                             const double *partials_in, double *partials_out, double *h_out)
    {
        __shared__ double shared[SharedSlots];
        const double h = sumPartials(partials_in, gridDim.x, shared);
        if (blockIdx.x == 0 && threadIdx.x == 0) *h_out = h;
        double sum = 0.0;
        for (long i = long(blockIdx.x) * BlockThreads + threadIdx.x; i < n; i += long(gridDim.x) * BlockThreads)
        {
            const double wi = w[i] - h * b[i];
            w[i] = wi;
            sum += wi * (next ? next[i] : wi);
        }
        sum = blockSum(sum, shared);
        if (threadIdx.x == 0) partials_out[blockIdx.x] = sum;
    }
} // namespace birkhoff
