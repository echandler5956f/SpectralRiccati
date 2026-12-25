#pragma once

#include "../linalg/node_blocks.hpp"
#include "reductions.cuh"

#include <cufft.h>

namespace birkhoff
{
    __device__ inline double alternatingSign(long k) { return (k & 1) ? -1.0 : 1.0; }

    __global__ inline void extendKernel(const double *in, double *ext, long n, bool halve_interior)
    {
        const long nn = n + 1;
        const long total = StateSize * 2 * n;
        for (long i = long(blockIdx.x) * BlockThreads + threadIdx.x; i < total; i += long(gridDim.x) * BlockThreads)
        {
            const long c = i / (2 * n), j = i % (2 * n);
            const long source = j <= n ? j : 2 * n - j;
            const double value = in[c * nn + source];
            ext[i] = (halve_interior && source != 0 && source != n) ? 0.5 * value : value;
        }
    }

    // Tabulating 1 / (k^2 - 1) and 1 / (2k) avoids high-latency FP64 divisions inside memory-bound spectral kernels.
    struct Reciprocals
    {
        const double *inv_square_less_one;
        const double *inv_twice;
        double inv_n;
    };

    __device__ inline double modal(const cufftDoubleComplex *spectrum, long k, long n, double inv_n)
    {
        const double a = alternatingSign(k) * spectrum[k].x * inv_n;
        return (k == 0 || k == n) ? 0.5 * a : a;
    }

    __global__ inline void tailPartials(const cufftDoubleComplex *spectrum, long n, Reciprocals r, double *partials)
    {
        __shared__ double shared[SharedSlots];
        const long c = blockIdx.y;
        const cufftDoubleComplex *spec = spectrum + c * (n + 1);
        double sum = 0.0;
        for (long k = 2 + long(blockIdx.x) * BlockThreads + threadIdx.x; k <= n; k += long(gridDim.x) * BlockThreads)
            sum += alternatingSign(k) * modal(spec, k, n, r.inv_n) * r.inv_square_less_one[k];
        sum = blockSum(sum, shared);
        if (threadIdx.x == 0) partials[c * ReductionBlocks + blockIdx.x] = sum;
    }

    __device__ inline void writeExtended(double *ext, long n, long k, double value)
    {
        ext[k] = value;
        if (k > 0 && k < n) ext[2 * n - k] = value;
    }

    __global__ inline void integrationCoefficients(const cufftDoubleComplex *spectrum, const double *tail_partials,
                                                   Reciprocals r, double *ext, long n)
    {
        __shared__ double shared[SharedSlots];
        const long c = blockIdx.y;
        const double tail = sumPartials(tail_partials + c * ReductionBlocks, ReductionBlocks, shared);
        const cufftDoubleComplex *spec = spectrum + c * (n + 1);
        double *out = ext + c * 2 * n;
        for (long k = long(blockIdx.x) * BlockThreads + threadIdx.x; k <= n; k += long(gridDim.x) * BlockThreads)
        {
            const double inv_n = r.inv_n;
            double value;
            if (k == 0) value = modal(spec, 0, n, inv_n) - 0.25 * modal(spec, 1, n, inv_n) - tail;
            else if (k == 1) value = -0.5 * (modal(spec, 0, n, inv_n) - 0.5 * modal(spec, 2, n, inv_n));
            else if (k < n)
            {
                value = alternatingSign(k) * 0.5 * (modal(spec, k - 1, n, inv_n) - modal(spec, k + 1, n, inv_n)) *
                        r.inv_twice[k];
                if (k == n - 1) value += alternatingSign(n - 1) * 0.5 * modal(spec, n, n, inv_n) * r.inv_twice[n + 1];
            }
            else value = alternatingSign(n) * modal(spec, n - 1, n, inv_n) * r.inv_twice[n];
            writeExtended(out, n, k, value);
        }
    }

    __global__ inline void integrationCoefficientsTranspose(const cufftDoubleComplex *spectrum, Reciprocals r,
                                                            double *ext, long n)
    {
        const long c = blockIdx.y;
        const cufftDoubleComplex *spec = spectrum + c * (n + 1);
        double *out = ext + c * 2 * n;
        const double half_inv_n = 0.5 * r.inv_n;
        auto z = [&](long k) { return alternatingSign(k) * spec[k].x; };
        for (long k = long(blockIdx.x) * BlockThreads + threadIdx.x; k <= n; k += long(gridDim.x) * BlockThreads)
        {
            double value;
            if (k == 0) value = half_inv_n * (z(0) + z(1));
            else if (k == 1) value = -half_inv_n * 0.25 * (z(2) - z(0));
            else
            {
                double column = -alternatingSign(k) * z(0) * r.inv_square_less_one[k] - z(k - 1) * r.inv_twice[k - 1];
                if (k < n) column += z(k + 1) * r.inv_twice[k + 1];
                value = alternatingSign(k) * half_inv_n * column;
                if (k == n) value += alternatingSign(n) * half_inv_n * z(n - 1) * r.inv_twice[n + 1];
            }
            writeExtended(out, n, k, value);
        }
    }

    __global__ inline void extractB(const cufftDoubleComplex *spectrum, const double *minuend, const double *scale,
                                    double *out, long n)
    {
        const long nn = n + 1;
        for (long i = long(blockIdx.x) * BlockThreads + threadIdx.x; i < StateSize * nn;
             i += long(gridDim.x) * BlockThreads)
        {
            double value = spectrum[i].x;
            if (minuend) value = minuend[i] - value;
            if (scale) value *= scale[i];
            out[i] = value;
        }
    }

    __global__ inline void extractBTranspose(const cufftDoubleComplex *spectrum, const double *w,
                                             const double *boundary, double *out, long n)
    {
        const long nn = n + 1;
        for (long i = long(blockIdx.x) * BlockThreads + threadIdx.x; i < StateSize * nn;
             i += long(gridDim.x) * BlockThreads)
        {
            const long c = i / nn, k = i % nn;
            double value = (k == 0 || k == n) ? spectrum[i].x : 2.0 * spectrum[i].x;
            if (boundary) value += w[k] * boundary[c];
            out[i] = value;
        }
    }
} // namespace birkhoff
