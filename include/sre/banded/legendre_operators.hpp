#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    struct LegendreOperatorLayout
    {
        int rho, depth;

        SRE_HD constexpr int band() const { return 2 * rho - 1; }
        SRE_HD constexpr int bandSize() const { return rho * depth * band(); }
        SRE_HD constexpr int size() const { return bandSize() + depth; }
    };

    // LegendreOperators stores the banded Jacobi matrix polynomials of (41) and (42) alongside the integration weights
    // ζ_m of (8).
    template <class Real, int Rho, int Depth>
    struct LegendreOperators
    {
        static constexpr int Band = LegendreOperatorLayout{Rho, Depth}.band(),
                             BandSize = LegendreOperatorLayout{Rho, Depth}.bandSize();
        static constexpr int Size = LegendreOperatorLayout{Rho, Depth}.size();
        const Real *entries;

        SRE_HD Real convolution(int k, int m, int l) const { return entries[(k * Depth + m) * Band + l - m + Rho - 1]; }
        SRE_HD Real integrationWeight(int m) const { return entries[BandSize + m]; }
    };
} // namespace sre
