#include "dense_birkhoff.hpp"
#include "grid/birkhoff_operator.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace birkhoff
{
    namespace
    {
        constexpr double kDenseTolerance = 1e-13;

        std::vector<double> toStd(const Vector &v) { return {v.data(), v.data() + v.size()}; }

        std::vector<double> unitVector(int size, int j)
        {
            std::vector<double> unit(size, 0.0);
            unit[j] = 1.0;
            return unit;
        }
    } // namespace

    TEST(BirkhoffOperator, MatchesTheDenseMatrixAndItsTranspose)
    {
        for (const int degree : {3, 4, 9, 16, 33, 64})
        {
            BirkhoffOperator op(degree);
            const test::Dense dense = test::denseB(toStd(op.get_nodes()));
            const int nn = degree + 1;
            std::vector<double> column(nn), row(nn);
            double max_error = 0.0;
            for (int j = 0; j < nn; ++j)
            {
                const std::vector<double> unit = unitVector(nn, j);
                op.applyB(unit.data(), column.data());
                op.applyBTranspose(unit.data(), row.data());
                for (int i = 0; i < nn; ++i)
                    max_error =
                        std::max({max_error, std::abs(column[i] - dense[i][j]), std::abs(row[i] - dense[j][i])});
            }
            EXPECT_LT(max_error, kDenseTolerance) << "degree " << degree;
        }
    }

    TEST(BirkhoffOperator, WeightsAreClenshawCurtis)
    {
        for (const int degree : {4, 9, 64, 1023, 1024})
        {
            const BirkhoffOperator op(degree);
            const std::vector<double> reference = test::clenshawCurtisWeights(degree);
            double max_error = 0.0, sum = 0.0;
            for (int j = 0; j <= degree; ++j)
            {
                max_error = std::max(max_error, std::abs(op.get_weights()[j] - reference[j]));
                sum += op.get_weights()[j];
            }
            EXPECT_LT(max_error, kDenseTolerance) << "degree " << degree;
            EXPECT_NEAR(sum, 2.0, kDenseTolerance) << "degree " << degree;
        }
    }

    TEST(BirkhoffOperator, TransposePassesTheDotProductTestOnLargeGrids)
    {
        for (const int degree : {1024, 4096, 1 << 16})
        {
            BirkhoffOperator op(degree);
            const int nn = degree + 1;
            std::mt19937_64 rng(7);
            std::normal_distribution<double> normal;
            std::vector<double> v(nn), y(nn), bv(nn), bty(nn);
            for (int i = 0; i < nn; ++i) v[i] = normal(rng), y[i] = normal(rng);
            op.applyB(v.data(), bv.data());
            op.applyBTranspose(y.data(), bty.data());
            double left = 0.0, right = 0.0, scale = 0.0;
            for (int i = 0; i < nn; ++i)
            {
                left += bv[i] * y[i];
                right += v[i] * bty[i];
                scale += std::abs(bv[i] * y[i]);
            }
            EXPECT_LT(std::abs(left - right) / scale, 1e-13) << "degree " << degree;
        }
    }

    TEST(BirkhoffOperator, ReproducesThePrintedTenPointMatrices)
    {
        // Reference 10-node entries for B^a and its trapezoidal preconditioner appear to two decimal places in [19].
        constexpr double kPrinted[10][10] = {
            {0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00},
            {0.02, 0.04, -0.00, 0.00, -0.00, 0.00, -0.00, 0.00, -0.00, 0.00},
            {0.00, 0.14, 0.10, -0.02, 0.01, -0.01, 0.00, -0.00, 0.00, -0.00},
            {0.02, 0.10, 0.26, 0.14, -0.02, 0.01, -0.01, 0.01, -0.01, 0.00},
            {0.01, 0.13, 0.21, 0.33, 0.17, -0.03, 0.02, -0.01, 0.01, -0.01},
            {0.02, 0.11, 0.24, 0.28, 0.37, 0.17, -0.03, 0.02, -0.02, 0.01},
            {0.01, 0.12, 0.22, 0.31, 0.33, 0.37, 0.16, -0.03, 0.02, -0.01},
            {0.01, 0.11, 0.23, 0.30, 0.35, 0.34, 0.32, 0.13, -0.03, 0.01},
            {0.01, 0.12, 0.22, 0.30, 0.34, 0.34, 0.30, 0.23, 0.08, -0.01},
            {0.01, 0.12, 0.23, 0.30, 0.34, 0.34, 0.30, 0.23, 0.12, 0.01},
        };
        constexpr double kPrintedDiagonal[10] = {0.01, 0.06, 0.11, 0.15, 0.17, 0.17, 0.15, 0.11, 0.06, 0.01};
        constexpr double kPrintedBelow[9] = {0.01, 0.12, 0.23, 0.30, 0.34, 0.34, 0.30, 0.23, 0.12};
        constexpr double kPrintedTolerance = 0.005 + 1e-12;

        BirkhoffOperator op(9);
        const test::Dense tilde = test::denseBTilde(toStd(op.get_weights()));
        std::vector<double> column(10);
        for (int j = 0; j < 10; ++j)
        {
            op.applyB(unitVector(10, j).data(), column.data());
            for (int i = 0; i < 10; ++i)
            {
                EXPECT_NEAR(column[i], kPrinted[i][j], kPrintedTolerance) << "B (" << i << ", " << j << ")";
                const double printed = i < j ? 0.0 : i == j ? kPrintedDiagonal[j] : kPrintedBelow[j];
                EXPECT_NEAR(tilde[i][j], printed, kPrintedTolerance) << "B~ (" << i << ", " << j << ")";
            }
        }
    }
} // namespace birkhoff
