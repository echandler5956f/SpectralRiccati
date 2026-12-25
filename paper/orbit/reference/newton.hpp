#pragma once

#include "transfer.hpp"

#include <array>
#include <cstddef>
#include <cstdio>
#include <utility>

namespace shooting
{
    template <class Real>
    Real size(const std::array<Real, 3> &v)
    {
        using std::abs;
        Real largest = 0;
        for (const Real &x : v)
            if (abs(x) > largest) largest = abs(x);
        return largest;
    }

    template <class Real>
    std::array<Real, 3> solve(std::array<std::array<Real, 3>, 3> m, std::array<Real, 3> b)
    {
        using std::abs;
        for (int k = 0; k < 3; ++k)
        {
            int pivot = k;
            for (int i = k + 1; i < 3; ++i)
                if (abs(m[i][k]) > abs(m[pivot][k])) pivot = i;
            std::swap(m[k], m[pivot]);
            std::swap(b[k], b[pivot]);
            for (int i = k + 1; i < 3; ++i)
            {
                const Real factor = m[i][k] / m[k][k];
                for (int j = k; j < 3; ++j) m[i][j] -= factor * m[k][j];
                b[i] -= factor * b[k];
            }
        }
        for (int k = 2; k >= 0; --k)
        {
            for (int j = k + 1; j < 3; ++j) b[k] -= m[k][j] * b[j];
            b[k] /= m[k][k];
        }
        return b;
    }

    template <class Real>
    bool shoot(const Transfer<Real> &problem, std::array<Real, 3> &p, const Real &sigma, const Real &tolerance,
               const Real &target, const Real &difference, bool extrapolation, bool print)
    {
        std::size_t steps;
        auto f = problem.residual(problem.integrate(p, tolerance, extrapolation, steps), sigma);
        for (int iteration = 0; iteration < 25; ++iteration)
        {
            if (print)
                std::printf("    newton %d: residual %.3e, %zu steps\n", iteration, double(size(f)), steps),
                    std::fflush(stdout);
            if (size(f) <= target) return true;
            std::array<std::array<Real, 3>, 3> jacobian;
            for (int j = 0; j < 3; ++j)
            {
                auto shifted = p;
                shifted[j] += difference;
                const auto g = problem.residual(problem.integrate(shifted, tolerance, extrapolation, steps), sigma);
                for (int i = 0; i < 3; ++i) jacobian[i][j] = (g[i] - f[i]) / difference;
            }
            const auto step = solve(jacobian, f);
            Real scale = 1;
            bool reduced = false;
            for (int halving = 0; halving < 12 && !reduced; ++halving, scale /= 2)
            {
                auto trial = p;
                for (int j = 0; j < 3; ++j) trial[j] -= scale * step[j];
                const auto g = problem.residual(problem.integrate(trial, tolerance, extrapolation, steps), sigma);
                if (size(g) < size(f)) p = trial, f = g, reduced = true;
            }
            if (!reduced) return false;
        }
        return false;
    }
} // namespace shooting
