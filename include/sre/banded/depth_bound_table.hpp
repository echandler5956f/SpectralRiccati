#pragma once

#include "sre/banded/chain_coefficient_table.hpp"
#include "sre/banded/depth_bound.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace sre
{
    inline float upwardFloat(long double x)
    {
        if (x == 0.0L) return 0.0f;
        float f = float(x);
        if ((long double)f < x) f = std::nextafter(f, INFINITY);
        return std::nextafter(f, INFINITY);
    }

    inline std::vector<float> depthBoundTable(const DepthBoundLayout &layout)
    {
        constexpr int Kinds = DepthBoundLayout::Kinds;
        const CandidateDepths &candidates = layout.candidates;
        const int rho = candidates.rho, band_width = 2 * rho - 1, head = layout.head(), section = head + 2 + 2 * rho;
        const std::vector<long double> infinite = legendreJacobiBand(section, section, rho);
        auto absolute = [=](const std::vector<long double> &band, int rows, int k, int m, int j) -> long double
        {
            if (m < 0 || j < 0 || m >= rows || j >= rows || std::abs(j - m) > k) return 0.0L;
            return std::fabs(band[(k * rows + m) * band_width + j - m + rho - 1]);
        };
        auto weight = [](int m) { return 0.5L / std::sqrt(4.0L * m * m - 1.0L); };
        auto product = [&](auto entry, int k, int m, int l, int inner, auto accepts)
        {
            long double sum = 0.0L;
            if (l >= 2 && accepts(m, l - 1, k)) sum += entry(k, m, l - 1) * weight(l);
            if (l + 1 <= inner && accepts(m, l + 1, k)) sum += entry(k, m, l + 1) * weight(l + 1);
            return sum;
        };
        auto infiniteEntry = [&](int k, int m, int j) { return absolute(infinite, section, k, m, j); };
        auto acceptAll = [](int, int, int) { return true; };
        std::vector<float> table(layout.size(), 0.0f);
        for (int m = 1; m <= head; ++m)
            for (int l = std::max(1, m - rho); l <= std::min(head, m + rho); ++l)
                for (int k = 0; k < rho; ++k)
                    table[layout.bandAt(k, m, l)] = upwardFloat(product(infiniteEntry, k, m, l, head + 1, acceptAll));
        for (int candidate = 0; candidate < candidates.bounded(); ++candidate)
        {
            const MajorantShape shape(candidates.depth(candidate), rho);
            const int depth = shape.depth, last_mode = shape.last_mode;
            const std::vector<long double> truncated = legendreJacobiBand(depth, depth, rho);
            auto truncatedEntry = [&](int k, int m, int j) { return absolute(truncated, depth, k, m, j); };
            auto shared = [&](int m, int j, int k) { return m + j + k <= 2 * depth - 2; };
            auto notShared = [&](int m, int j, int k) { return !shared(m, j, k); };
            for (int m = shape.edge; m <= last_mode; ++m)
                for (int l = shape.edge; l <= last_mode; ++l)
                    for (int k = 0; k < rho; ++k)
                    {
                        const long double values[Kinds] = {
                            product(truncatedEntry, k, m, l, last_mode, acceptAll),
                            product(truncatedEntry, k, m, l, last_mode, shared),
                            product(truncatedEntry, k, m, l, last_mode, notShared),
                            product(infiniteEntry, k, m, l, last_mode, notShared) +
                                (l == last_mode ? infiniteEntry(k, m, depth) * weight(depth) : 0.0L)};
                        for (int kind = 0; kind < Kinds; ++kind)
                            table[layout.blockAt(k, candidate, Majorant(kind), m, l)] = upwardFloat(values[kind]);
                    }
        }
        for (int l = 1; l <= rho; ++l)
            for (int k = 0; k < rho; ++k) table[layout.lowAt(l) + k] = upwardFloat(infiniteEntry(k, l, 1));
        for (int m = 1; m <= layout.weights(); ++m) table[layout.weightAt(m)] = upwardFloat(weight(m));
        for (int k = 0; k < rho; ++k) table[layout.growthAt(k)] = upwardFloat((2 * k + 1) * std::sqrt(2.0L * k + 1));
        return table;
    }
} // namespace sre
