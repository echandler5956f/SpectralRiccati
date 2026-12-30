#include "sre/runtime/device_buffer.hpp"
#include "sre/team/team_launch.cuh"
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
        constexpr int kBlockLanes = 512;
        constexpr int kThreadInverseLimit = 64;
        using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        constexpr double kDoubleTolerance = 1e-13;
        constexpr double kFloatTolerance = 2e-5;

        template <class Real>
        constexpr double toleranceFor = std::is_same_v<Real, double> ? kDoubleTolerance : kFloatTolerance;

        std::vector<double> randomMatrix(int rows, int cols, std::mt19937 &generator)
        {
            std::normal_distribution<double> normal;
            std::vector<double> m(std::size_t(rows) * cols);
            for (double &e : m) e = normal(generator);
            return m;
        }

        template <int R, int K, int C, bool TransposeA, bool TransposeB, int StrideA, int StrideB, int StrideOut,
                  class Real, int W>
        __global__ void __launch_bounds__(kBlockLanes) multiplyKernel(const Real *a, const Real *b, Real *out)
        {
            extern __shared__ __align__(16) char scratch[];
            const Team<W> team = blockTeam<W>(scratch);
            teamMultiply<R, K, C, TransposeA, TransposeB, StrideA, StrideB, StrideOut>(team, a, b, out, Real(0.5),
                                                                                       Real(2));
        }

        template <int N, class Real, int W>
        __global__ void __launch_bounds__(W) inverseKernel(Real *a)
        {
            extern __shared__ __align__(16) char scratch[];
            teamInverse<N>(Team<W>{int(threadIdx.x), 0xffffffffu, scratch}, a);
        }

        template <int R, int K, int C, bool TransposeA, bool TransposeB, class Real, int Pad = 0, int W = kBlockLanes>
        void expectProduct(std::mt19937 &generator)
        {
            constexpr int RowsA = TransposeA ? K : R, ColsA = TransposeA ? R : K, StrideA = ColsA + Pad;
            constexpr int RowsB = TransposeB ? C : K, ColsB = TransposeB ? K : C, StrideB = ColsB + Pad;
            constexpr int StrideOut = C + 8;
            const std::vector<double> a = randomMatrix(RowsA, StrideA, generator),
                                      b = randomMatrix(RowsB, StrideB, generator),
                                      out = randomMatrix(R, StrideOut, generator);
            auto cast = [](const std::vector<double> &v) { return std::vector<Real>(v.begin(), v.end()); };
            DeviceBuffer<Real> da(a.size()), db(b.size()), dout(out.size());
            da.upload(cast(a)), db.upload(cast(b)), dout.upload(cast(out));
            launchClusters<W>(multiplyKernel<R, K, C, TransposeA, TransposeB, StrideA, StrideB, StrideOut, Real, W>, 1,
                              nullptr, da.data(), db.data(), dout.data());
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
            const std::vector<Real> got = dout.download();
            const Eigen::Map<const Dense> fa(a.data(), RowsA, StrideA), fb(b.data(), RowsB, StrideB),
                mo(out.data(), R, StrideOut);
            const Dense ma = fa.leftCols(ColsA), mb = fb.leftCols(ColsB);
            const Dense opa = TransposeA ? Dense(ma.transpose()) : ma, opb = TransposeB ? Dense(mb.transpose()) : mb;
            const Dense expected = 0.5 * opa * opb + 2 * mo.leftCols(C);
            double worst = 0;
            for (int r = 0; r < R; ++r)
            {
                for (int c = 0; c < C; ++c)
                    worst = std::max(worst, std::abs(double(got[r * StrideOut + c]) - expected(r, c)));
                for (int c = C; c < StrideOut; ++c) EXPECT_EQ(double(got[r * StrideOut + c]), double(Real(mo(r, c))));
            }
            EXPECT_LT(worst, toleranceFor<Real> * opa.norm() * opb.norm() / std::sqrt(double(R * C)))
                << R << " x " << K << " x " << C << " transposes " << TransposeA << TransposeB;
        }

        template <int N, class Real, int W = kBlockLanes>
        void expectInverse(std::mt19937 &generator)
        {
            const std::vector<double> a = randomMatrix(N, N, generator);
            const std::vector<Real> cast(a.begin(), a.end());
            DeviceBuffer<Real> da(a.size());
            da.upload(cast);
            inverseKernel<N, Real, W><<<1, W, blockTeamScratch(W)>>>(da.data());
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
            const std::vector<Real> got = da.download();
            Dense inverse(N, N);
            for (int e = 0; e < N * N; ++e) inverse.data()[e] = double(got[e]);
            const Eigen::Map<const Dense> ma(a.data(), N, N);
            EXPECT_LT((ma * inverse - Dense::Identity(N, N)).norm() / (ma.norm() * inverse.norm()), toleranceFor<Real>)
                << "N = " << N;
            if constexpr (N <= kThreadInverseLimit)
            {
                std::vector<Real> thread = cast;
                teamInverse<N>(Team<1>{0}, thread.data());
                double worst = 0;
                for (int e = 0; e < N * N; ++e) worst = std::max(worst, std::abs(double(thread[e]) - double(got[e])));
                EXPECT_LT(worst, 100 * toleranceFor<Real> * inverse.norm())
                    << "N = " << N << " against the thread team";
            }
        }
    } // namespace

    TEST(TeamBlockLinalg, TiledAndPlainProductsMatchEigen)
    {
        std::mt19937 generator(3);
        expectProduct<72, 72, 72, false, false, double>(generator);
        expectProduct<72, 72, 72, true, false, double>(generator);
        expectProduct<72, 72, 72, false, true, double>(generator);
        expectProduct<72, 72, 72, true, true, double>(generator);
        expectProduct<144, 144, 144, false, false, float>(generator);
        expectProduct<72, 144, 72, true, true, float>(generator);
        expectProduct<70, 70, 70, false, true, float>(generator);
        expectProduct<14, 14, 14, true, false, double>(generator);
    }

    TEST(TeamBlockLinalg, ProductsOfAnyShapeMatchEigen)
    {
        std::mt19937 generator(5);
        expectProduct<30, 62, 46, false, false, float, 3>(generator);
        expectProduct<30, 62, 46, true, true, float, 3>(generator);
        expectProduct<100, 28, 100, true, false, float, 1>(generator);
        expectProduct<100, 28, 100, false, true, float>(generator);
        expectProduct<152, 60, 152, false, false, float>(generator);
        expectProduct<304, 60, 304, false, true, float, 3>(generator);
        expectProduct<304, 304, 60, true, false, float>(generator);
        expectProduct<304, 304, 304, false, false, double>(generator);
        expectProduct<17, 5, 3, true, true, double, 1>(generator);
    }

    // Multi-pass block products on narrow teams verify 4-scalar packet alignment at every slab boundary.
    TEST(TeamBlockLinalg, ProductsInSeveralPassesMatchEigen)
    {
        std::mt19937 generator(6);
        expectProduct<144, 144, 144, false, false, float, 0, 128>(generator);
        expectProduct<144, 144, 144, true, true, float, 0, 128>(generator);
        expectProduct<144, 144, 144, false, false, double, 0, 128>(generator);
        expectProduct<160, 160, 160, false, false, float, 0, 256>(generator);
        expectProduct<160, 160, 160, true, false, float, 0, 256>(generator);
    }

    TEST(TeamBlockLinalg, ClusterProductsMatchEigen)
    {
        if (!deviceHasClusters()) GTEST_SKIP() << "this GPU has no thread-block clusters";
        constexpr int Cluster = 4 * kBlockLanes;
        std::mt19937 generator(7);
        expectProduct<72, 72, 72, false, false, float, 0, Cluster>(generator);
        expectProduct<72, 72, 72, true, true, float, 0, Cluster>(generator);
        expectProduct<72, 144, 30, true, false, float, 3, Cluster>(generator);
        expectProduct<30, 62, 46, false, true, float, 3, Cluster>(generator);
        expectProduct<304, 60, 304, false, true, float, 0, Cluster>(generator);
        expectProduct<17, 5, 3, true, true, double, 1, Cluster>(generator);
    }

    TEST(TeamBlockLinalg, InverseMatchesTheThreadTeam)
    {
        std::mt19937 generator(11);
        expectInverse<14, double>(generator);
        expectInverse<28, float>(generator);
        expectInverse<72, double>(generator);
        expectInverse<72, float>(generator);
        expectInverse<144, float>(generator);
        expectInverse<144, double>(generator);
    }

    // Narrow-block inversions exercise uneven panel counts per warp, idle trailing warps, and identity-padded tail
    // panels.
    TEST(TeamBlockLinalg, InversesOfAnySizeOnNarrowBlocks)
    {
        std::mt19937 generator(13);
        expectInverse<12, float, 128>(generator);
        expectInverse<36, float, 128>(generator);
        expectInverse<37, double, 128>(generator);
        expectInverse<74, float, 256>(generator);
        expectInverse<72, float, 128>(generator);
        expectInverse<72, double, 256>(generator);
        expectInverse<140, float>(generator);
        expectInverse<101, float, 256>(generator);
    }
} // namespace sre
