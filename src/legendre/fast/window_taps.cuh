#pragma once

#include "fast/window.hpp"

#include <cuda_runtime.h>

namespace sre::legendre
{
    struct TapPoint
    {
        int piece;
        double u;
    };

    __device__ inline TapPoint tapPoint(double offset)
    {
        const double scaled = offset * WindowPieces;
        const int piece = min(WindowPieces - 1, static_cast<int>(scaled));
        return {piece, 2.0 * (scaled - piece) - 1.0};
    }

    __device__ inline double windowTap(const double *table, TapPoint point, int tap)
    {
        const double *c = table + (static_cast<long>(point.piece) * WindowWidth + tap) * (WindowDegree + 1);
        double value = c[WindowDegree];
#pragma unroll
        for (int power = WindowDegree - 1; power >= 0; --power) value = fma(value, point.u, c[power]);
        return value;
    }

    __device__ inline void windowTaps(const double *table, TapPoint point, double *taps)
    {
#pragma unroll
        for (int tap = 0; tap < WindowWidth; ++tap) taps[tap] = windowTap(table, point, tap);
    }
} // namespace sre::legendre
