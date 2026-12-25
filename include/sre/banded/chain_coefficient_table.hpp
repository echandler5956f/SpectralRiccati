#pragma once

#include "sre/banded/chain_coefficients.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <vector>

namespace sre
{
    inline std::vector<long double> legendreJacobiBand(int depth, int rows, int rho)
    {
        const int band = 2 * rho - 1;
        auto weight = [](int k) { return 0.5L / std::sqrt(4.0L * k * k - 1.0L); };
        std::vector<long double> polynomials(std::size_t(rho) * rows * band, 0.0L);
        auto entry = [&](int k, int m, int l) -> long double &
        { return polynomials[(k * rows + m) * band + l - m + rho - 1]; };
        auto value = [&](int k, int m, int l)
        { return m < 0 || l < 0 || m >= depth || l >= depth || std::abs(l - m) > k ? 0.0L : entry(k, m, l); };
        for (int m = 0; m < depth; ++m) entry(0, m, m) = 1.0L;
        for (int k = 0; k + 1 < rho; ++k)
            for (int m = 0; m < depth; ++m)
                for (int l = std::max(0, m - k - 1); l <= std::min(depth - 1, m + k + 1); ++l)
                {
                    long double sum = 0;
                    if (m > 0) sum += m * weight(m) * value(k, m - 1, l);
                    if (m + 1 < depth) sum += (m + 1) * weight(m + 1) * value(k, m + 1, l);
                    if (k > 0) sum -= k * weight(k) * value(k - 1, m, l);
                    entry(k + 1, m, l) = sum / ((k + 1) * weight(k + 1));
                }
        return polynomials;
    }

    template <class Real>
    std::vector<Real> chainCoefficientTable(const ChainTableLayout &layout, int depth)
    {
        std::vector<long double> exact = legendreJacobiBand(depth, layout.depth, layout.rho);
        exact.resize(layout.size(), 0.0L);
        for (int m = 1; m < layout.depth; ++m) exact[layout.bandSize() + m] = 0.5L / std::sqrt(4.0L * m * m - 1.0L);
        std::vector<Real> table(layout.size());
        std::transform(exact.begin(), exact.end(), table.begin(), [](long double x) { return Real(double(x)); });
        return table;
    }
} // namespace sre
