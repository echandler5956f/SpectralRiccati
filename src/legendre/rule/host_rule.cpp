#include "rule/host_rule.hpp"

#include "host/legendre_series.hpp"
#include "host/parallel_for.hpp"

#include <cmath>
#include <cstddef>

namespace sre::legendre
{
    namespace
    {
        // Tricomi's initial angle estimate starts within O(s^{-2}), so five quadratic Newton steps reach the
        // long-double precision floor even at s = 2.
        constexpr int NewtonSteps = 5;

        long double angleBase(int stages, int j) { return (4.0L * j + 3.0L) * kPi / (4.0L * stages + 2.0L); }

        struct Residual
        {
            long double value;
            long double derivative;
        };

        // Evaluating P_s(cos theta) in y = 2 sin^2(theta / 2) avoids 1 - cos(theta) cancellation near theta = 0.
        Residual legendreAtAngle(int stages, long double theta)
        {
            const long double sin_half = std::sin(0.5L * theta);
            const long double y = 2.0L * sin_half * sin_half;
            long double p = 1.0L, d = 0.0L;
            for (int k = 0; k < stages; ++k)
            {
                d = k == 0 ? -y : (k * d - (2 * k + 1) * y * p) / (k + 1);
                p += d;
            }
            return {p, stages * (d - y * p) / std::sin(theta)};
        }
    } // namespace

    HostRule computeHostRule(int stages)
    {
        HostRule rule{std::vector<long double>(stages, 0.0L), std::vector<long double>(stages)};
        const long double scale = stages + 0.5L;
        parallelFor((stages + 1) / 2,
                    [&](int j)
                    {
                        const int mirror = stages - 1 - j;
                        const long double base = angleBase(stages, j);
                        long double offset = j == mirror ? 0.0L : 1.0L / (8.0L * scale * scale * std::tan(base));
                        Residual residual = legendreAtAngle(stages, base + offset);
                        for (int step = 0; step < NewtonSteps && j != mirror; ++step)
                        {
                            offset -= residual.value / residual.derivative;
                            residual = legendreAtAngle(stages, base + offset);
                        }
                        rule.angle_offsets[j] = offset;
                        rule.angle_offsets[mirror] = -offset;
                        rule.weights[j] = rule.weights[mirror] = 1.0L / (residual.derivative * residual.derivative);
                    });
        return rule;
    }

    long double nodeAngle(const HostRule &rule, int j)
    {
        const int stages = static_cast<int>(rule.angle_offsets.size());
        if (j < 0) return 0.0L;
        if (j >= stages) return kPi;
        return angleBase(stages, j) + rule.angle_offsets[j];
    }

    HostNodes nodesOf(const HostRule &rule)
    {
        const std::size_t stages = rule.weights.size();
        HostNodes out{std::vector<double>(stages), std::vector<double>(stages), std::vector<double>(stages),
                      std::vector<double>(stages + 1)};
        for (std::size_t j = 0; j <= stages; ++j)
        {
            const long double half = 0.5L * nodeAngle(rule, int(j)), previous_half = 0.5L * nodeAngle(rule, int(j) - 1);
            // The identity sin^2(a) - sin^2(b) = sin(a + b) sin(a - b) forms c_j - c_{j-1} without cancellation.
            out.view_widths[j] = static_cast<double>(std::sin(half + previous_half) * std::sin(half - previous_half));
            if (j == stages) break;
            out.nodes[j] = static_cast<double>(std::sin(half) * std::sin(half));
            out.complements[j] = static_cast<double>(std::cos(half) * std::cos(half));
            out.weights[j] = static_cast<double>(rule.weights[j]);
        }
        return out;
    }
} // namespace sre::legendre
