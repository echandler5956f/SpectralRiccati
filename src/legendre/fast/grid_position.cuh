#pragma once

#include "fast/grid_layout.hpp"

#include <cuda_runtime.h>

namespace sre::legendre
{
    struct GridPosition
    {
        long anchor;
        double offset;
    };

    __device__ inline GridPosition normalizePosition(long whole, double fraction)
    {
        const double shift = floor(fraction);
        return {whole + static_cast<long>(shift), fraction - shift};
    }

    __device__ inline long nodeAnchor(long j, const GridLayout &layout)
    {
        return (4 * j + 3) * layout.half_size / (2 * layout.stages + 1);
    }

    __device__ inline long nodesThrough(long position, const GridLayout &layout)
    {
        const long numerator = (position + 1) * (2 * layout.stages + 1) - 3 * layout.half_size - 1;
        return numerator < 0 ? 0 : min(layout.stages, numerator / (4 * layout.half_size) + 1);
    }

    // Splitting (4j + 3) M / (2s + 1) into a 64-bit quotient and remainder preserves 2e-16 grid-spacing precision.
    // Forming theta_j in a single double would instead lose O(s) ULPs.
    __device__ inline GridPosition nodePosition(long j, const GridLayout &layout, double angle_offset)
    {
        const long numerator = (4 * j + 3) * layout.half_size, denominator = 2 * layout.stages + 1;
        const long whole = numerator / denominator;
        return normalizePosition(whole, static_cast<double>(numerator - whole * denominator) * layout.node_fraction -
                                            0.5 + angle_offset * layout.samples_per_radian);
    }

    __device__ inline long reflectFine(long m, long fine_size)
    {
        return m < 0 ? -1 - m : (m >= fine_size ? 2 * fine_size - 1 - m : m);
    }

    // The M-point complex IDCT packs samples (4i, 4i + 2) in grid[i] and (4i + 3, 4i + 1) in grid[M - 1 - i].
    template <class Complex>
    __device__ inline auto fineSampleSlot(Complex *grid, long half_size, long m) -> decltype(&grid->x)
    {
        const long i = m >> 2;
        switch (m & 3)
        {
        case 0:
            return &grid[i].x;
        case 2:
            return &grid[i].y;
        case 1:
            return &grid[half_size - 1 - i].y;
        default:
            return &grid[half_size - 1 - i].x;
        }
    }

    __device__ inline double fineSample(const double2 *grid, long half_size, long m)
    {
        return *fineSampleSlot(grid, half_size, m);
    }
} // namespace sre::legendre
