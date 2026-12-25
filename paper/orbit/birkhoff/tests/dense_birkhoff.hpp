#pragma once

#include <vector>

namespace birkhoff::test
{
    using Dense = std::vector<std::vector<double>>;

    // Direct Gauss-Legendre quadrature of the Lagrange basis forms B^a without relying on fast cosine transforms.
    Dense denseB(const std::vector<double> &nodes);
    Dense denseBTilde(const std::vector<double> &weights);
    std::vector<double> clenshawCurtisWeights(int n);
} // namespace birkhoff::test
