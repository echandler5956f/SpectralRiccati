#pragma once

#include <type_traits>

namespace sre
{
    // Small FP64 systems with 2N <= 8 run one thread per view to avoid shuffle traffic on scarce FP64 units. Wider or
    // single-precision systems assign one lane per resolvent row.
    template <int N, class Real>
    inline constexpr int TeamWidthFor = std::is_same_v<Real, double> && 2 * N <= 8 ? 1
                                        : 2 * N <= 2                               ? 2
                                        : 2 * N <= 4                               ? 4
                                        : 2 * N <= 8                               ? 8
                                        : 2 * N <= 16                              ? 16
                                                                                   : 32;
} // namespace sre
