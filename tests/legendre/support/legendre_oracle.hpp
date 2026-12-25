#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace sre::test
{
    using Real = long double;
    inline constexpr Real kPi = 3.141592653589793238462643383279502884L;

    // Measuring each coordinate from the nearer endpoint of the unit interval avoids 1 - c cancellation when Gauss
    // nodes cluster near 0 or 1.
    struct Point
    {
        Real near;
        bool lower;
    };

    struct LegendrePair
    {
        Real value;
        Real previous;
    };

    // The incremental difference recurrence for q_k = L_k - L_{k-1} evaluates L_n near 1 without subtractive
    // cancellation.
    inline LegendrePair legendreNearOne(int n, Real y)
    {
        Real p = 1, q = 0, previous = 1;
        for (int k = 0; k < n; ++k)
        {
            previous = p;
            q = (k * q - (2 * k + 1) * y * p) / (k + 1);
            p += q;
        }
        return {p, previous};
    }

    inline std::vector<Real> modesAt(Point point, int count)
    {
        std::vector<Real> phi(count);
        const Real y = 2 * point.near;
        Real p = 1, q = 0;
        for (int k = 0; k < count; ++k)
        {
            phi[k] = ((point.lower && k % 2) ? -1 : 1) * std::sqrt(Real(2 * k + 1)) * p;
            q = (k * q - (2 * k + 1) * y * p) / (k + 1);
            p += q;
        }
        return phi;
    }

    struct Node
    {
        Point point;
        Real weight;
    };

    // Four extended-precision Newton steps polish each FP64 node distance and quadrature weight to long-double
    // accuracy.
    inline Node refineNode(int s, bool lower, double start)
    {
        Real y = 2 * Real(start), derivative = 1;
        for (int step = 0; step < 4; ++step)
        {
            const LegendrePair pair = legendreNearOne(s, y);
            derivative = -s * (pair.previous - (1 - y) * pair.value) / (y * (2 - y));
            y -= pair.value / derivative;
        }
        return {{y / 2, lower}, 1 / (y * (2 - y) * derivative * derivative)};
    }

    inline std::vector<Point> refineNodes(const std::vector<double> &nodes, const std::vector<double> &complements)
    {
        const int s = static_cast<int>(nodes.size());
        std::vector<Point> points(s);
        for (int i = 0; i < s; ++i) points[i] = refineNode(s, 2 * i < s, 2 * i < s ? nodes[i] : complements[i]).point;
        return points;
    }

    struct UnitGauss
    {
        std::vector<Real> points;
        std::vector<Real> weights;
    };

    inline UnitGauss unitGauss(int n)
    {
        UnitGauss rule{std::vector<Real>(n), std::vector<Real>(n)};
        for (int i = 0; i < n; ++i)
        {
            Real x = -std::cos(kPi * (i + 0.75L) / (n + 0.5L));
            Real derivative = 1;
            for (int step = 0; step < 8; ++step)
            {
                Real p0 = 1, p1 = x;
                for (int k = 1; k < n; ++k)
                {
                    const Real p2 = ((2 * k + 1) * x * p1 - k * p0) / (k + 1);
                    p0 = p1;
                    p1 = p2;
                }
                derivative = n * (p0 - x * p1) / (1 - x * x);
                x -= p1 / derivative;
            }
            rule.points[i] = (1 + x) / 2;
            rule.weights[i] = 1 / ((1 - x * x) * derivative * derivative);
        }
        return rule;
    }

    struct View
    {
        Point lower_end;
        Point upper_end;
        Real width;
    };

    inline View viewBetween(Point a, Point b)
    {
        return {a, b, a.lower == b.lower ? (a.lower ? b.near - a.near : a.near - b.near) : 1 - a.near - b.near};
    }

    inline View viewOf(const std::vector<Point> &nodes, int v)
    {
        return viewBetween(v == 0 ? Point{0, true} : nodes[v - 1],
                           v == static_cast<int>(nodes.size()) ? Point{0, false} : nodes[v]);
    }

    inline Point viewPoint(const View &view, Real t)
    {
        const Real from_below = view.lower_end.near + view.width * t;
        if (view.lower_end.lower && (view.upper_end.lower || from_below <= 0.5L)) return {from_below, true};
        return {view.upper_end.near + view.width * (1 - t), false};
    }

    inline Real localMode(int k, Real t) { return std::sqrt(Real(2 * k + 1)) * std::legendre(k, 2 * t - 1); }

    inline std::vector<Real> viewModes(const std::vector<Point> &nodes, const std::vector<double> &modes, int fields,
                                       int view_modes, int points_per_view)
    {
        const int s = static_cast<int>(nodes.size());
        const UnitGauss rule = unitGauss(points_per_view);
        std::vector<Real> local(static_cast<std::size_t>(fields) * view_modes * (s + 1), 0);
        for (int v = 0; v <= s; ++v)
        {
            const View view = viewOf(nodes, v);
            for (int r = 0; r < points_per_view; ++r)
            {
                const std::vector<Real> phi = modesAt(viewPoint(view, rule.points[r]), s);
                for (int f = 0; f < fields; ++f)
                {
                    Real value = 0;
                    for (int k = 0; k < s; ++k) value += phi[k] * modes[static_cast<std::size_t>(f) * s + k];
                    for (int k = 0; k < view_modes; ++k)
                        local[(static_cast<std::size_t>(f) * view_modes + k) * (s + 1) + v] +=
                            rule.weights[r] * localMode(k, rule.points[r]) * value;
                }
            }
        }
        return local;
    }
} // namespace sre::test
