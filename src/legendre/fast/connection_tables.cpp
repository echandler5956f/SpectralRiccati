#include "fast/connection_tables.hpp"

#include "host/legendre_series.hpp"

#include <cmath>
#include <cstddef>

namespace sre::legendre
{
    namespace
    {
        std::vector<long double> points(int order)
        {
            std::vector<long double> t(order);
            for (int a = 0; a < order; ++a) t[a] = std::cos((2 * a + 1) * kPi / (2 * order));
            return t;
        }

        long double lagrange(const std::vector<long double> &t, int a, long double x)
        {
            long double value = 1.0L;
            for (std::size_t b = 0; b < t.size(); ++b)
                if (static_cast<int>(b) != a) value *= (x - t[b]) / (t[a] - t[b]);
            return value;
        }

        // Shifting arguments below 512 upward via Lambda(z) = Lambda(z + 1) (z + 1) / (z + 1/2) bounds the asymptotic
        // series truncation error below 1e-21 in long double.
        constexpr long double kSeriesFrom = 512.0L;

        long double lambda(long double z)
        {
            long double factor = 1.0L;
            for (; z < kSeriesFrom; z += 1.0L) factor *= (z + 1.0L) / (z + 0.5L);
            const long double r = 1.0L / z;
            return factor * std::sqrt(r) *
                   (1.0L +
                    r * (-1.0L / 8 +
                         r * (1.0L / 128 +
                              r * (5.0L / 1024 +
                                   r * (-21.0L / 32768 + r * (-399.0L / 262144 +
                                                              r * (869.0L / 4194304 + r * (39325.0L / 33554432))))))));
        }
    } // namespace

    std::vector<long double> chebyshevPoints(int order) { return points(order); }

    std::vector<long double> leafInterpolation(int order, int leaf, int max_leaf)
    {
        const auto t = points(order);
        std::vector<long double> table(static_cast<std::size_t>(max_leaf) * order, 0.0L);
        for (int j = 0; j < leaf; ++j)
            for (int a = 0; a < order; ++a)
                table[static_cast<std::size_t>(j) * order + a] = lagrange(t, a, (2.0L * j + 1.0L - leaf) / leaf);
        return table;
    }

    std::vector<long double> childInterpolation(int order)
    {
        const auto t = points(order);
        std::vector<long double> table(static_cast<std::size_t>(2) * order * order);
        for (int child = 0; child < 2; ++child)
            for (int a = 0; a < order; ++a)
                for (int b = 0; b < order; ++b)
                    table[(static_cast<std::size_t>(child) * order + a) * order + b] =
                        lagrange(t, a, 0.5L * (t[b] + 2 * child - 1));
        return table;
    }

    std::vector<long double> lambdaAtIntegers(int count)
    {
        std::vector<long double> table(count);
        long double value = std::sqrt(kPi);
        for (int n = 0; n < count; ++n)
        {
            table[n] = value;
            value *= (n + 0.5L) / (n + 1.0L);
        }
        return table;
    }

    std::vector<long double> levelDifferenceFactors(int order, int leaf, int levels)
    {
        const auto t = points(order);
        std::vector<long double> table;
        table.reserve(static_cast<std::size_t>(levels - 1) * 2 * order * order);
        for (int level = 2; level <= levels; ++level)
        {
            const long double width = static_cast<long double>(static_cast<long>(leaf) << (levels - level));
            for (int separation = 2; separation <= 3; ++separation)
                for (int a = 0; a < order; ++a)
                    for (int b = 0; b < order; ++b)
                        table.push_back(lambda(separation * width + 0.5L * width * (t[b] - t[a])));
        }
        return table;
    }
} // namespace sre::legendre
