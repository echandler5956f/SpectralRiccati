#pragma once

#include <cmath>
#include <vector>

namespace sre::test
{
    struct ReferenceRule
    {
        std::vector<long double> nodes, weights, view_widths;
    };

    inline ReferenceRule referenceRule(int s)
    {
        constexpr int kNewtonSteps = 100;
        constexpr long double kNewtonTolerance = 1e-19L;
        ReferenceRule rule;
        rule.nodes.resize(s);
        rule.weights.resize(s);
        for (int i = 0; i < s; ++i)
        {
            long double t = std::cos(3.14159265358979323846264338327950288L * (i + 0.75L) / (s + 0.5L)), dp = 0;
            for (int it = 0; it < kNewtonSteps; ++it)
            {
                long double p0 = 1, p1 = t;
                for (int k = 2; k <= s; ++k)
                {
                    const long double p2 = ((2 * k - 1) * t * p1 - (k - 1) * p0) / k;
                    p0 = p1;
                    p1 = p2;
                }
                if (s == 1) p0 = 1;
                dp = s * (t * p1 - p0) / (t * t - 1);
                const long double dt = p1 / dp;
                t -= dt;
                if (std::fabs(dt) < kNewtonTolerance) break;
            }
            rule.nodes[s - 1 - i] = (1 + t) / 2;
            rule.weights[s - 1 - i] = 1 / ((1 - t * t) * dp * dp);
        }
        rule.view_widths.resize(s + 1);
        for (int j = 0; j <= s; ++j)
            rule.view_widths[j] = (j == s ? 1.0L : rule.nodes[j]) - (j == 0 ? 0.0L : rule.nodes[j - 1]);
        return rule;
    }

    inline std::vector<long double> legendreValues(int count, long double c)
    {
        std::vector<long double> out(count);
        const long double t = 2 * c - 1;
        long double p0 = 1, p1 = t;
        for (int k = 0; k < count; ++k)
        {
            long double value;
            if (k == 0) value = 1;
            else if (k == 1) value = t;
            else
            {
                value = ((2 * k - 1) * t * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = value;
            }
            out[k] = std::sqrt(2.0L * k + 1) * value;
        }
        return out;
    }
} // namespace sre::test
