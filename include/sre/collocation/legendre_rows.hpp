#pragma once

#include "sre/collocation/legendre_series.hpp"
#include "sre/legendre/legendre_constants.hpp"

#include <vector>

namespace sre
{
    inline std::vector<double> legendreRow(int count, double c)
    {
        std::vector<double> row(count);
        legendreSeries(count, c, [&](int k, double p) { row[k] = p; });
        return row;
    }

    // Exact polynomial integration by (8) retains the degree-count Legendre term.
    // That highest mode vanishes at the Gauss-Legendre nodes yet contributes between them.
    inline std::vector<double> antiderivativeRow(int count, double c)
    {
        const std::vector<double> p = legendreRow(count + 1, c);
        std::vector<double> row(count);
        row[0] = 0.5 * p[0] + integrationWeight<double>(1) * p[1];
        for (int j = 1; j < count; ++j)
            row[j] = integrationWeight<double>(j + 1) * p[j + 1] - integrationWeight<double>(j) * p[j - 1];
        return row;
    }
} // namespace sre
