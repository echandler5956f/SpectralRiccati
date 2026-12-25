#include "dense_birkhoff.hpp"

#include <cmath>
#include <numbers>

namespace birkhoff::test
{
    namespace
    {
        struct Rule
        {
            std::vector<double> nodes, weights;
        };

        Rule gaussLegendre(int m)
        {
            Rule rule{std::vector<double>(m), std::vector<double>(m)};
            for (int i = 0; i < m; ++i)
            {
                double z = std::cos(std::numbers::pi * (i + 0.75) / (m + 0.5));
                double slope = 0.0;
                for (int newton = 0; newton < 100; ++newton)
                {
                    double previous = 1.0, current = z;
                    for (int k = 2; k <= m; ++k)
                    {
                        const double next = ((2.0 * k - 1.0) * z * current - (k - 1.0) * previous) / k;
                        previous = current;
                        current = next;
                    }
                    slope = m * (z * current - previous) / (z * z - 1.0);
                    const double correction = current / slope;
                    z -= correction;
                    if (std::abs(correction) < 1e-16) break;
                }
                rule.nodes[i] = z;
                rule.weights[i] = 2.0 / ((1.0 - z * z) * slope * slope);
            }
            return rule;
        }

        double lagrangePolynomial(const std::vector<double> &nodes, int j, double t)
        {
            const int n = int(nodes.size()) - 1;
            const auto weight = [n](int k) { return (k % 2 == 0 ? 1.0 : -1.0) * ((k == 0 || k == n) ? 0.5 : 1.0); };
            double numerator = 0.0, denominator = 0.0;
            for (int k = 0; k <= n; ++k)
            {
                if (t == nodes[k]) return k == j ? 1.0 : 0.0;
                const double term = weight(k) / (t - nodes[k]);
                if (k == j) numerator = term;
                denominator += term;
            }
            return numerator / denominator;
        }
    } // namespace

    Dense denseB(const std::vector<double> &nodes)
    {
        const int n = int(nodes.size()) - 1;
        const Rule rule = gaussLegendre(n / 2 + 2);
        Dense b(n + 1, std::vector<double>(n + 1, 0.0));
        for (int i = 0; i <= n; ++i)
        {
            const double half_length = 0.5 * (nodes[i] + 1.0);
            for (int j = 0; j <= n; ++j)
            {
                double integral = 0.0;
                for (std::size_t q = 0; q < rule.nodes.size(); ++q)
                    integral +=
                        rule.weights[q] * lagrangePolynomial(nodes, j, -1.0 + half_length * (rule.nodes[q] + 1.0));
                b[i][j] = half_length * integral;
            }
        }
        return b;
    }

    Dense denseBTilde(const std::vector<double> &weights)
    {
        const int size = int(weights.size());
        Dense b(size, std::vector<double>(size, 0.0));
        for (int i = 0; i < size; ++i)
            for (int j = 0; j <= i; ++j) b[i][j] = i == j ? 0.5 * weights[j] : weights[j];
        return b;
    }

    std::vector<double> clenshawCurtisWeights(int n)
    {
        const bool even = n % 2 == 0;
        const double last = even ? double(n) * n - 1.0 : double(n) * n;
        const auto theta = [n](int j) { return std::numbers::pi * j / n; };
        std::vector<double> w(n + 1, 1.0 / last);
        for (int j = 1; j < n; ++j)
        {
            double v = 1.0;
            for (int k = 1; k <= (n - 1) / 2; ++k) v -= 2.0 * std::cos(2.0 * k * theta(j)) / (4.0 * k * k - 1.0);
            if (even) v -= std::cos(n * theta(j)) / last;
            w[j] = 2.0 * v / n;
        }
        return w;
    }
} // namespace birkhoff::test
