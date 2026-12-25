#pragma once

#include "sre/collocation/legendre_series.hpp"
#include "sre/collocation/node_geometry.hpp"
#include "sre/runtime/host_device.hpp"

namespace sre
{
    // Two extra stencil nodes beyond 2 * Rho in (46) suppress Lebesgue amplification near both horizon endpoints.
    SRE_HD constexpr int stencilWidth(int rho) { return 2 * rho + 2; }
    template <int Rho>
    inline constexpr int StencilWidth = stencilWidth(Rho);

    template <int Rho>
    struct ViewStencil
    {
        int first;
        double weights[Rho][StencilWidth<Rho>];
    };

    // Local coordinates use nodes on the left half of the horizon and endpoint complements on the right half.
    // That split avoids cancellation near 0 and 1.
    template <int Rho>
    SRE_HD ViewStencil<Rho> viewStencil(const NodeGeometry &geometry, int v)
    {
        constexpr int Nodes = StencilWidth<Rho>;
        constexpr int Points = (Nodes + Rho) / 2;
        const int stages = geometry.stages;
        ViewStencil<Rho> stencil;
        int first = v - Nodes / 2;
        first = first < 0 ? 0 : (first + Nodes > stages ? stages - Nodes : first);
        stencil.first = first;
        const bool right_half = 2 * v > stages;
        const double left = v == 0 ? 0.0 : geometry.nodes[v - 1];
        const double left_complement = v == 0 ? 1.0 : geometry.complements[v - 1];
        const double width = geometry.view_widths[v];
        double theta[Nodes];
        for (int i = 0; i < Nodes; ++i)
            theta[i] = right_half ? (left_complement - geometry.complements[first + i]) / width
                                  : (geometry.nodes[first + i] - left) / width;
        for (int k = 0; k < Rho; ++k)
            for (int i = 0; i < Nodes; ++i) stencil.weights[k][i] = 0.0;
        for (int r = 0; r < Points; ++r)
        {
            const QuadraturePoint point = gaussLegendrePoint(Points, r);
            double legendre[Rho];
            legendreSeries(Rho, point.node, [&](int k, double p) { legendre[k] = p; });
            for (int i = 0; i < Nodes; ++i)
            {
                double lagrange = point.weight;
                for (int l = 0; l < Nodes; ++l)
                    if (l != i) lagrange *= (point.node - theta[l]) / (theta[i] - theta[l]);
                for (int k = 0; k < Rho; ++k) stencil.weights[k][i] += legendre[k] * lagrange;
            }
        }
        return stencil;
    }
} // namespace sre
