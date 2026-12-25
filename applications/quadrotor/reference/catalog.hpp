#pragma once

#include "fourier_reference.cuh"

#include <array>
#include <cmath>
#include <initializer_list>

namespace sre::quadrotor
{
    struct CatalogTerm
    {
        double amplitude;
        int harmonic;
        double phase;
    };

    inline FourierSeries catalogSeries(std::initializer_list<CatalogTerm> terms)
    {
        FourierSeries series{};
        for (const CatalogTerm &t : terms)
            series.terms[series.count++] = {t.harmonic, t.amplitude * std::cos(t.phase),
                                            -t.amplitude * std::sin(t.phase)};
        return series;
    }

    struct CatalogProblem
    {
        const char *name;
        FourierReference reference;
    };

    // The benchmark catalog pairs the 3 s Lissajous trajectory of Section VIII-B with three periodic 3D flight paths.
    inline std::array<CatalogProblem, 4> scorecardProblems()
    {
        constexpr double kHalfPi = 1.5707963267948966;
        auto problem = [](const char *name, double period, std::initializer_list<CatalogTerm> x,
                          std::initializer_list<CatalogTerm> y, std::initializer_list<CatalogTerm> z, int windings)
        {
            return CatalogProblem{name,
                                  {period,
                                   {catalogSeries(x), catalogSeries(y), catalogSeries(z)},
                                   catalogSeries({{0.0, 0, 0.0}}),
                                   {-4.0, 0.0, 1.5},
                                   windings}};
        };
        return {problem("default_lissajous", 3.0, {{4.0, 0, 0.0}, {-4.0, 1, 0.0}}, {{0.8, 2, -kHalfPi}},
                        {{0.5, 1, -kHalfPi}}, 0),
                problem("vertical_loop", 0.875, {{1.0, 1, 0.0}}, {{0.0, 0, 0.0}}, {{1.0, 1, -kHalfPi}}, 0),
                problem("yaw_spin_clover", 5.75, {{3.6, 1, 0.0}, {0.68, 3, 0.0}},
                        {{0.88, 1, -kHalfPi}, {-0.3, 3, -kHalfPi}}, {{1.28, 2, -1.2707963267948966}}, 2),
                problem("high_ratio_lissajous", 12.5, {{3.8, 1, 0.0}}, {{0.98, 4, -1.3207963267948966}},
                        {{1.42, 5, -1.7707963267948965}}, 0)};
    }
} // namespace sre::quadrotor
