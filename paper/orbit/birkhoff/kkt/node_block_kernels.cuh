#pragma once

#include "../linalg/node_blocks.hpp"
#include "block_launch.hpp"

namespace birkhoff
{
    __device__ inline void loadBlock(const double *blocks, long node, double (&m)[BlockEntries])
    {
        const double2 *p = reinterpret_cast<const double2 *>(blocks + BlockEntries * node);
#pragma unroll
        for (int i = 0; i < BlockEntries / 2; ++i)
        {
            const double2 pair = p[i];
            m[2 * i] = pair.x;
            m[2 * i + 1] = pair.y;
        }
    }

    __device__ inline void multiply(const double (&m)[BlockEntries], const double (&x)[StateSize],
                                    double (&y)[StateSize])
    {
#pragma unroll
        for (int c = 0; c < StateSize; ++c) y[c] = m[c] * x[0] + m[4 + c] * x[1] + m[8 + c] * x[2] + m[12 + c] * x[3];
    }

    __device__ inline void multiplyTranspose(const double (&m)[BlockEntries], const double (&x)[StateSize],
                                             double (&y)[StateSize])
    {
#pragma unroll
        for (int d = 0; d < StateSize; ++d)
            y[d] = m[4 * d] * x[0] + m[4 * d + 1] * x[1] + m[4 * d + 2] * x[2] + m[4 * d + 3] * x[3];
    }

    __global__ inline void blockMultiplyKernel(const double *g, const double *gu, const double *v,
                                               const double *v_control, double *work, long nn)
    {
        const long k = long(blockIdx.x) * BlockThreads + threadIdx.x;
        if (k >= nn) return;
        double m[BlockEntries], x[StateSize], y[StateSize];
        loadBlock(g, k, m);
#pragma unroll
        for (int c = 0; c < StateSize; ++c) x[c] = v[c * nn + k];
        multiply(m, x, y);
        if (gu)
            for (int c = 0; c < StateSize; ++c) y[c] += gu[c * nn + k] * v_control[k];
#pragma unroll
        for (int c = 0; c < StateSize; ++c) work[c * nn + k] = y[c];
    }

    __global__ inline void blockMultiplyTransposeKernel(const double *g, const double *x, const double *minuend,
                                                        double *out, long nn)
    {
        const long k = long(blockIdx.x) * BlockThreads + threadIdx.x;
        if (k >= nn) return;
        double m[BlockEntries], in[StateSize], y[StateSize];
        loadBlock(g, k, m);
#pragma unroll
        for (int c = 0; c < StateSize; ++c) in[c] = x[c * nn + k];
        multiplyTranspose(m, in, y);
#pragma unroll
        for (int c = 0; c < StateSize; ++c) out[c * nn + k] = minuend[c * nn + k] - y[c];
    }
} // namespace birkhoff
