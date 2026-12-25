#pragma once

#include <vector>

namespace sre::legendre
{
    // Shifted Legendre parity phi_k(1 - c) = (-1)^k phi_k(c) lets the dense operators for (7) and (46) tabulate only
    // the lower half of the nodes and views. In analysis, an odd rule halves its midpoint weight because symmetric
    // folding adds that node to itself.
    struct DenseShape
    {
        int stages;
        int view_modes;

        int halfNodes() const { return (stages + 1) / 2; }
        int halfModes() const { return (stages + 1) / 2; }
        int halfViews() const { return (stages + 2) / 2; }
    };

    struct DenseTables
    {
        std::vector<double> synthesis;
        std::vector<double> analysis;
        std::vector<double> view_modes;
    };

    DenseTables buildDenseTables(DenseShape shape);
} // namespace sre::legendre
