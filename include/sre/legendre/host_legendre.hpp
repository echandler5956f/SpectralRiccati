#pragma once

#include "sre/collocation/node_geometry.hpp"
#include "sre/legendre/dense_product_tables.hpp"

#include <vector>

namespace sre
{
    // HostLegendre precomputes the Gauss-Legendre quadrature rule and the parity-split dense W-transform and local
    // view tables of (7) and (46) in host memory for up to DenseMaxStages stages.
    class HostLegendre
    {
    public:
        HostLegendre(int stages, int view_modes);

        NodeGeometry geometry() const;
        DenseProductTables tables() const;

    private:
        int stages_, view_modes_;
        std::vector<double> nodes_, complements_, weights_, view_widths_;
        std::vector<double> synthesis_, analysis_, views_;
    };
} // namespace sre
