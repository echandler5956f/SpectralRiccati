#pragma once

#include "block_launch.hpp"

namespace birkhoff
{
    __global__ inline void scaleInto(const double *in, double alpha, double *out, long n)
    {
        for (long i = long(blockIdx.x) * BlockThreads + threadIdx.x; i < n; i += long(gridDim.x) * BlockThreads)
            out[i] = alpha * in[i];
    }

    __global__ inline void axpyKernel(double alpha, const double *x, double *y, long n)
    {
        for (long i = long(blockIdx.x) * BlockThreads + threadIdx.x; i < n; i += long(gridDim.x) * BlockThreads)
            y[i] += alpha * x[i];
    }
} // namespace birkhoff
