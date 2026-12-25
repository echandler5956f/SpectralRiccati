#pragma once

#include "sre/runtime/device_buffer.hpp"

#include <vector>

namespace sre::legendre
{
    // On a 2x-oversampled cosine grid, a width-16 Kaiser-Bessel window with beta = 37.28 suppresses band-edge aliasing
    // to 5e-15. Tabulating degree-4 polynomials across 512 subintervals matches FP64 evaluation roundoff inside a
    // 320 KB L2-resident table.
    inline constexpr int WindowWidth = 16;
    inline constexpr long double kWindowShape = 37.28L;
    inline constexpr int WindowReach = WindowWidth / 2 - 1;
    inline constexpr int WindowPieces = 512;
    inline constexpr int WindowDegree = 4;

    const std::vector<double> &windowTable();
    DeviceBuffer<double> deviceWindowTable();
    double windowNormalization();
} // namespace sre::legendre
