#pragma once

#include "node_block_kernels.cuh"

namespace birkhoff
{
    // Forward substitution advances carries by M_k = I + w_k G_k E_k, while backward substitution advances them
    // by M_k^T. Both directions therefore share one set of composed forward chunk transition matrices.

    // Sixteen-node chunks expose over a thousand GPU threads at N = 2^14 while keeping the radix-16 scan tree
    // to two or three levels.
    inline constexpr int ChunkLength = 16;

    template <bool Transpose>
    __global__ void substituteChunks(const double *g, const double *e, const double *w, const double *v,
                                     const double *carries, double *out, double *ends, long nn)
    {
        const long t = long(blockIdx.x) * BlockThreads + threadIdx.x;
        const long first = t * ChunkLength;
        if (first >= nn) return;
        const long last = min(first + ChunkLength, nn);
        double s[StateSize];
#pragma unroll
        for (int c = 0; c < StateSize; ++c) s[c] = carries ? carries[StateSize * t + c] : 0.0;
        double gm[BlockEntries], em[BlockEntries], gn[BlockEntries], en[BlockEntries];
        double r[StateSize], xi[StateSize], y[StateSize];
        const long length = last - first;
        loadBlock(g, Transpose ? last - 1 : first, gn);
        loadBlock(e, Transpose ? last - 1 : first, en);
        for (long step = 0; step < length; ++step)
        {
            const long k = Transpose ? last - 1 - step : first + step;
#pragma unroll
            for (int i = 0; i < BlockEntries; ++i)
            {
                gm[i] = gn[i];
                em[i] = en[i];
            }
            if (step + 1 < length)
            {
                loadBlock(g, Transpose ? k - 1 : k + 1, gn);
                loadBlock(e, Transpose ? k - 1 : k + 1, en);
            }
            const double weight = w[k];
            if (!Transpose)
            {
#pragma unroll
                for (int c = 0; c < StateSize; ++c) r[c] = v[c * nn + k] + s[c];
                multiply(em, r, xi);
                multiply(gm, xi, y);
#pragma unroll
                for (int c = 0; c < StateSize; ++c) s[c] += weight * y[c];
            }
            else
            {
                multiplyTranspose(gm, s, y);
#pragma unroll
                for (int c = 0; c < StateSize; ++c) r[c] = weight * y[c] + v[c * nn + k];
                multiplyTranspose(em, r, xi);
#pragma unroll
                for (int c = 0; c < StateSize; ++c) s[c] += xi[c];
            }
            if (out)
#pragma unroll
                for (int c = 0; c < StateSize; ++c) out[c * nn + k] = xi[c];
        }
        if (!out)
#pragma unroll
            for (int c = 0; c < StateSize; ++c) ends[StateSize * t + c] = s[c];
    }

    __global__ inline void composeNodeChunks(const double *g, const double *e, const double *w, double *maps, long nn)
    {
        const long t = long(blockIdx.x) * BlockThreads + threadIdx.x;
        const long first = t * ChunkLength;
        if (first >= nn) return;
        const long last = min(first + ChunkLength, nn);
        double s[BlockEntries];
        for (int i = 0; i < BlockEntries; ++i) s[i] = (i % 5 == 0) ? 1.0 : 0.0;
        double gm[BlockEntries], em[BlockEntries], r[StateSize], xi[StateSize], y[StateSize];
        for (long k = first; k < last; ++k)
        {
            loadBlock(g, k, gm);
            loadBlock(e, k, em);
            for (int j = 0; j < StateSize; ++j)
            {
                for (int c = 0; c < StateSize; ++c) r[c] = s[4 * j + c];
                multiply(em, r, xi);
                multiply(gm, xi, y);
                for (int c = 0; c < StateSize; ++c) s[4 * j + c] += w[k] * y[c];
            }
        }
        for (int i = 0; i < BlockEntries; ++i) maps[BlockEntries * t + i] = s[i];
    }

    __global__ inline void composeGroups(const double *maps, long count, double *group_maps)
    {
        const long g = long(blockIdx.x) * BlockThreads + threadIdx.x;
        const long first = g * ChunkLength;
        if (first >= count) return;
        const long last = min(first + ChunkLength, count);
        double s[BlockEntries], m[BlockEntries], column[StateSize], y[StateSize];
        for (int i = 0; i < BlockEntries; ++i) s[i] = (i % 5 == 0) ? 1.0 : 0.0;
        for (long i = first; i < last; ++i)
        {
            loadBlock(maps, i, m);
            for (int j = 0; j < StateSize; ++j)
            {
                for (int c = 0; c < StateSize; ++c) column[c] = s[4 * j + c];
                multiply(m, column, y);
                for (int c = 0; c < StateSize; ++c) s[4 * j + c] = y[c];
            }
        }
        for (int i = 0; i < BlockEntries; ++i) group_maps[BlockEntries * g + i] = s[i];
    }

    template <bool Transpose>
    __global__ void foldGroups(const double *maps, const double *offsets, long count, double *group_offsets,
                               const double *group_carries, double *carries_out)
    {
        const long g = long(blockIdx.x) * BlockThreads + threadIdx.x;
        const long first = g * ChunkLength;
        if (first >= count) return;
        const long last = min(first + ChunkLength, count);
        double s[StateSize], m[BlockEntries], y[StateSize];
#pragma unroll
        for (int c = 0; c < StateSize; ++c) s[c] = group_carries ? group_carries[StateSize * g + c] : 0.0;
        for (long step = 0; step < last - first; ++step)
        {
            const long i = Transpose ? last - 1 - step : first + step;
            if (carries_out)
#pragma unroll
                for (int c = 0; c < StateSize; ++c) carries_out[StateSize * i + c] = s[c];
            loadBlock(maps, i, m);
            if (Transpose) multiplyTranspose(m, s, y);
            else multiply(m, s, y);
#pragma unroll
            for (int c = 0; c < StateSize; ++c) s[c] = y[c] + offsets[StateSize * i + c];
        }
        if (!carries_out)
#pragma unroll
            for (int c = 0; c < StateSize; ++c) group_offsets[StateSize * g + c] = s[c];
    }
} // namespace birkhoff
