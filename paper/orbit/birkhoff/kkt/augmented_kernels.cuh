#pragma once

#include "node_block_kernels.cuh"
#include "reductions.cuh"

namespace birkhoff
{
    __global__ inline void quadraturePartials(const double *w, const double *work, long nn, double *partials)
    {
        __shared__ double shared[SharedSlots];
        const long c = blockIdx.y;
        double sum = 0.0;
        for (long k = long(blockIdx.x) * BlockThreads + threadIdx.x; k < nn; k += long(gridDim.x) * BlockThreads)
            sum += w[k] * work[c * nn + k];
        sum = blockSum(sum, shared);
        if (threadIdx.x == 0) partials[c * ReductionBlocks + blockIdx.x] = sum;
    }

    __global__ inline void finishBoundary(const double *partials, const double *base, double sign, const double *scale,
                                          double *out)
    {
        __shared__ double shared[SharedSlots];
        const int c = blockIdx.x;
        const double quadrature = sumPartials(partials + c * ReductionBlocks, ReductionBlocks, shared);
        if (threadIdx.x != 0) return;
        const double value = base[c] + sign * quadrature;
        out[c] = scale ? value * scale[c] : value;
    }

    __global__ inline void adjointRows(const double *g, const double *gu, const double *mu, const double *l,
                                       const double *z, const double *dx, const double *sdx, double *out, long nn)
    {
        const long k = long(blockIdx.x) * BlockThreads + threadIdx.x;
        if (k >= nn) return;
        double m[BlockEntries], in[StateSize], y[StateSize];
        loadBlock(g, k, m);
#pragma unroll
        for (int c = 0; c < StateSize; ++c) in[c] = mu[c * nn + k];
        multiplyTranspose(m, in, y);
#pragma unroll
        for (int c = 0; c < StateSize; ++c)
        {
            const long i = c * nn + k;
            out[i] = (l[i] - y[c] + dx[i] * z[i]) / sdx[i];
        }
        double control = 0.0;
#pragma unroll
        for (int c = 0; c < StateSize; ++c) control -= gu[c * nn + k] * in[c];
        const long i = StateSize * nn + k;
        out[i] = (control + dx[i] * z[i]) / sdx[i];
        if (k < StateSize)
        {
            const long b = (StateSize + 1) * nn + k;
            out[b] = (l[StateSize * nn + k] + dx[b] * z[b]) / sdx[b];
        }
    }

    __global__ inline void weightedStateRhs(const double *g, const double *w, const double *boundary, const double *dx,
                                            double *state, long nn)
    {
        const long k = long(blockIdx.x) * BlockThreads + threadIdx.x;
        if (k >= nn) return;
        double m[BlockEntries], in[StateSize], y[StateSize];
        loadBlock(g, k, m);
#pragma unroll
        for (int c = 0; c < StateSize; ++c) in[c] = w[k] * boundary[c];
        multiplyTranspose(m, in, y);
#pragma unroll
        for (int c = 0; c < StateSize; ++c)
        {
            const long i = c * nn + k;
            state[i] = state[i] * dx[i] + y[c];
        }
    }

    __global__ inline void splitPreconditionerInput(const double *u, const double *sdx, const double *sdc, double *z,
                                                    double *dual, long n, long m)
    {
        for (long i = long(blockIdx.x) * BlockThreads + threadIdx.x; i < n + m; i += long(gridDim.x) * BlockThreads)
        {
            if (i < n) z[i] = u[i] / sdx[i];
            else dual[i - n] = u[i] / sdc[i - n];
        }
    }

    // Dividing dual rows by sqrt(D_X) and multiplying constraint rows by sqrt(D_C) maps the X* x C Hilbert norm
    // onto the Euclidean l^2 norm minimized inside GMRES.
    __global__ inline void scaleRhs(double *rhs, const double *sdx, const double *sdc, long n, long m)
    {
        for (long i = long(blockIdx.x) * BlockThreads + threadIdx.x; i < n + m; i += long(gridDim.x) * BlockThreads)
            rhs[i] = i < n ? rhs[i] / sdx[i] : rhs[i] * sdc[i - n];
    }
} // namespace birkhoff
