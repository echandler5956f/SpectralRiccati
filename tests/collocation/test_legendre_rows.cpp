#include "sre/collocation/legendre_rows.hpp"

#include "../support/reference_legendre.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr int Count = 24;
        constexpr double kRowTolerance = 1e-13;
    } // namespace

    TEST(LegendreRows, BasisRowMatchesTheReference)
    {
        for (double c : {0.0, 0.137, 0.5, 0.91, 1.0})
        {
            const std::vector<double> row = legendreRow(Count, c);
            const std::vector<long double> reference = test::legendreValues(Count, c);
            for (int k = 0; k < Count; ++k) EXPECT_NEAR(row[k], double(reference[k]), kRowTolerance) << "k " << k;
        }
    }

    TEST(LegendreRows, AntiderivativeRowIntegratesTheSeries)
    {
        std::mt19937 generator(3);
        std::normal_distribution<double> normal;
        std::vector<double> modes(Count);
        for (double &m : modes) m = normal(generator);
        const test::ReferenceRule rule = test::referenceRule(Count);
        for (double c : {0.0, 0.21, 0.5, 0.77, 1.0})
        {
            const std::vector<double> row = antiderivativeRow(Count, c);
            double value = 0;
            for (int j = 0; j < Count; ++j) value += modes[j] * row[j];
            long double integral = 0;
            for (int q = 0; q < Count; ++q)
            {
                const std::vector<long double> p = test::legendreValues(Count, c * rule.nodes[q]);
                long double series = 0;
                for (int k = 0; k < Count; ++k) series += modes[k] * p[k];
                integral += c * rule.weights[q] * series;
            }
            EXPECT_NEAR(value, double(integral), kRowTolerance) << "c " << c;
        }
    }
} // namespace sre
