#pragma once

namespace sre
{
    // Any polynomial of degree below s turns through at most half an oscillation between adjacent zeros of P_s.
    // Eight Gauss nodes therefore integrate the mean local projection in (46) to machine precision for every s, and
    // higher local modes add one node per two degrees.
    inline constexpr int BaseViewPoints = 8;

    constexpr int viewQuadraturePoints(int view_modes) { return BaseViewPoints + view_modes / 2; }
} // namespace sre
