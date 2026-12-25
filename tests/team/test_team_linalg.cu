#include "sre/runtime/device_buffer.hpp"
#include "sre/team/team_linalg.cuh"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr int Size = 28;
        constexpr int Columns = 28;
        constexpr double kBackwardErrorTolerance = 1e-14;
        constexpr double kWidthAgreement = 1e-12;

        using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        std::vector<double> randomMatrix(int rows, int cols, std::mt19937 &generator)
        {
            std::normal_distribution<double> normal;
            std::vector<double> m(std::size_t(rows) * cols);
            for (double &e : m) e = normal(generator);
            return m;
        }

        template <int W>
        SRE_HD void solve(const Team<W> &team, double *a, double *b, double *scratch)
        {
            teamInverse<Size>(team, a);
            teamMultiply<Size, Size, Columns>(team, a, b, scratch);
            teamCopy<Size * Columns>(team, scratch, b);
        }

        __global__ void warpSolveKernel(double *a, double *b, double *scratch)
        {
            solve<32>(Team<32>{int(threadIdx.x)}, a, b, scratch);
        }

        void expectSolves(const std::vector<double> &a, const std::vector<double> &b)
        {
            std::vector<double> lu = a, x = b, scratch(b.size());
            solve<1>(Team<1>{0}, lu.data(), x.data(), scratch.data());
            const Eigen::Map<const Dense> ma(a.data(), Size, Size), mb(b.data(), Size, Columns),
                mx(x.data(), Size, Columns);
            EXPECT_LT((ma * mx - mb).norm() / (ma.norm() * mx.norm()), kBackwardErrorTolerance);

            DeviceBuffer<double> da(a.size()), db(b.size()), ds(b.size());
            da.upload(a);
            db.upload(b);
            warpSolveKernel<<<1, 32>>>(da.data(), db.data(), ds.data());
            const std::vector<double> warp = db.download();
            for (std::size_t e = 0; e < x.size(); ++e)
                EXPECT_NEAR(warp[e], x[e], kWidthAgreement * (1 + std::abs(x[e])));
        }
    } // namespace

    TEST(TeamLinalg, InverseSolvesGeneralSystems)
    {
        std::mt19937 generator(5);
        for (int trial = 0; trial < 5; ++trial)
            expectSolves(randomMatrix(Size, Size, generator), randomMatrix(Size, Columns, generator));
    }

    TEST(TeamLinalg, MultiplyMatchesEigen)
    {
        std::mt19937 generator(8);
        const std::vector<double> a = randomMatrix(Size, Size, generator), b = randomMatrix(Size, Size, generator);
        std::vector<double> c(a.size());
        teamMultiply<Size, Size, Size, true, false>(Team<1>{0}, a.data(), b.data(), c.data());
        const Eigen::Map<const Dense> ma(a.data(), Size, Size), mb(b.data(), Size, Size), mc(c.data(), Size, Size);
        EXPECT_LT((ma.transpose() * mb - mc).norm(), 1e-13 * ma.norm() * mb.norm());
    }

    TEST(TeamLinalg, InverseOfNonFiniteInputStaysInBounds)
    {
        constexpr int Small = 3;
        constexpr double kGuard = 12345.0;
        const double nan = std::nan("");
        double buffer[3 * Small * Small];
        for (double &g : buffer) g = kGuard;
        const double a[Small * Small] = {2, nan, 0, 1, 3, 1, 0, 1, 4};
        for (int e = 0; e < Small * Small; ++e) buffer[Small * Small + e] = a[e];
        teamInverse<Small>(Team<1>{0}, buffer + Small * Small);
        for (int e = 0; e < Small * Small; ++e)
        {
            EXPECT_EQ(buffer[e], kGuard);
            EXPECT_EQ(buffer[2 * Small * Small + e], kGuard);
        }
        bool any_nan = false;
        for (int e = 0; e < Small * Small; ++e) any_nan = any_nan || std::isnan(buffer[Small * Small + e]);
        EXPECT_TRUE(any_nan);
    }
} // namespace sre
