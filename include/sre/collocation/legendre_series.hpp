#pragma once

#include "sre/runtime/host_device.hpp"

#include <cmath>

namespace sre
{
    template <class Visit>
    SRE_HD void legendreSeries(int count, double c, Visit &&visit)
    {
        const double t = 2.0 * c - 1.0;
        double previous = 1.0, current = t;
        for (int k = 0; k < count; ++k)
        {
            double value;
            if (k == 0) value = 1.0;
            else if (k == 1) value = t;
            else
            {
                value = ((2 * k - 1) * t * current - (k - 1) * previous) / k;
                previous = current;
                current = value;
            }
            visit(k, ::sqrt(2.0 * k + 1.0) * value);
        }
    }

    struct QuadraturePoint
    {
        double node;
        double weight;
    };

    SRE_HD QuadraturePoint gaussLegendrePoint(int q, int r)
    {
        constexpr int kNewtonSteps = 8;
        double x = ::cos(3.141592653589793 * (q - r - 0.25) / (q + 0.5)), derivative = 1.0;
        for (int step = 0; step < kNewtonSteps; ++step)
        {
            double p0 = 1.0, p1 = x;
            for (int k = 2; k <= q; ++k)
            {
                const double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            if (q == 1) p0 = 1.0;
            derivative = q * (x * p1 - p0) / (x * x - 1.0);
            x -= p1 / derivative;
        }
        return {0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * derivative * derivative)};
    }
} // namespace sre
