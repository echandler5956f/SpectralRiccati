#include "dense/dense_tables.hpp"

#include "host/legendre_series.hpp"
#include "host/parallel_for.hpp"
#include "rule/host_rule.hpp"
#include "sre/legendre/view_quadrature.hpp"

#include <cmath>
#include <cstddef>

namespace sre::legendre
{
    namespace
    {
        // Two extra Gauss points oversample the local view quadrature in long double before rounding once to double.
        constexpr int TableMarginPoints = 2;

        void fillNodeTables(DenseShape shape, const HostRule &rule, DenseTables &tables)
        {
            const int half_nodes = shape.halfNodes(), half_modes = shape.halfModes();
            parallelFor(
                half_nodes,
                [&](int i)
                {
                    const long double sin_half = std::sin(0.5L * nodeAngle(rule, i));
                    const long double weight = (i == shape.stages - 1 - i ? 0.5L : 1.0L) * rule.weights[i];
                    forEachMode(
                        sin_half * sin_half, shape.stages,
                        [&](int k, long double value)
                        {
                            tables.synthesis[static_cast<std::size_t>(k) * half_nodes + i] = static_cast<double>(value);
                            tables.analysis[(static_cast<std::size_t>(k % 2) * half_nodes + i) * half_modes + k / 2] =
                                static_cast<double>(weight * value);
                        });
                });
        }

        void fillViewTable(DenseShape shape, const HostRule &rule, DenseTables &tables)
        {
            const int half_views = shape.halfViews(), rows = shape.view_modes * half_views;
            const int points = viewQuadraturePoints(shape.view_modes) + TableMarginPoints;
            const HostRule quadrature = computeHostRule(points);
            std::vector<long double> abscissae(points);
            std::vector<long double> local(static_cast<std::size_t>(points) * shape.view_modes);
            for (int r = 0; r < points; ++r)
            {
                const long double sin_half = std::sin(0.5L * nodeAngle(quadrature, r));
                abscissae[r] = sin_half * sin_half;
                forEachMode(
                    abscissae[r], shape.view_modes, [&](int g, long double value)
                    { local[static_cast<std::size_t>(r) * shape.view_modes + g] = quadrature.weights[r] * value; });
            }
            const auto fillView = [&](int v)
            {
                const long double half = 0.5L * nodeAngle(rule, v), previous_half = 0.5L * nodeAngle(rule, v - 1);
                const long double start = std::sin(previous_half) * std::sin(previous_half);
                const long double width = std::sin(half + previous_half) * std::sin(half - previous_half);
                std::vector<long double> sums(static_cast<std::size_t>(shape.stages) * shape.view_modes, 0.0L);
                for (int r = 0; r < points; ++r)
                {
                    const long double *weights = local.data() + static_cast<std::size_t>(r) * shape.view_modes;
                    forEachMode(start + width * abscissae[r], shape.stages,
                                [&](int l, long double value)
                                {
                                    long double *sum = sums.data() + static_cast<std::size_t>(l) * shape.view_modes;
                                    for (int g = 0; g < shape.view_modes; ++g) sum[g] += weights[g] * value;
                                });
                }
                for (int l = 0; l < shape.stages; ++l)
                    for (int g = 0; g < shape.view_modes; ++g)
                        tables.view_modes[static_cast<std::size_t>(l) * rows + g * half_views + v] =
                            static_cast<double>(sums[static_cast<std::size_t>(l) * shape.view_modes + g]);
            };
            parallelFor(half_views, fillView);
        }
    } // namespace

    DenseTables buildDenseTables(DenseShape shape)
    {
        const std::size_t stages = shape.stages;
        DenseTables tables{std::vector<double>(stages * shape.halfNodes()),
                           std::vector<double>(std::size_t(2) * shape.halfNodes() * shape.halfModes(), 0.0),
                           std::vector<double>(stages * shape.view_modes * shape.halfViews())};
        const HostRule rule = computeHostRule(shape.stages);
        fillNodeTables(shape, rule, tables);
        fillViewTable(shape, rule, tables);
        return tables;
    }
} // namespace sre::legendre
