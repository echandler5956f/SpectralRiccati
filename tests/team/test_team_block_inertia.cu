#include "sre/runtime/device_buffer.hpp"
#include "sre/team/team_inertia.cuh"
#include "sre/team/team_launch.cuh"
#include "sre/team/team_spectral_bound.cuh"

#include "../support/tile_layout.hpp"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

namespace sre
{
    namespace
    {
        using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        struct Measures
        {
            int negative_eigenvalues, determinant_sign, largest_lane;
            float spectral_bound;
        };

        template <int N, int W>
        __global__ void __launch_bounds__(Team<W>::BlockLanes)
            measureKernel(const float *symmetric, const float *general, char *workspace, Measures *out)
        {
            extern __shared__ __align__(16) char scratch[];
            const Team<W> team = blockTeam<W>(scratch);
            TeamArena<W> arena{workspace};
            SpectralBoundWork<N, W> work(arena);
            Measures m;
            if constexpr (!Team<W>::Cluster)
            {
                m.negative_eigenvalues = teamNegativeEigenvalues(team, TeamTile<const float, N, N, W>{symmetric});
                m.determinant_sign = teamDeterminantSign(team, TeamTile<const float, N, N, W>{general});
            }
            m.spectral_bound = teamSpectralBound(team, TeamTile<float, N, N, W>{const_cast<float *>(general)}, work);
            m.largest_lane = team.reduce(team.lane, [](int a, int b) { return a > b ? a : b; });
            if (team.lane == 0) *out = m;
        }

        Dense randomMatrix(int n, std::mt19937 &generator)
        {
            std::normal_distribution<double> normal;
            return Dense::NullaryExpr(n, n, [&] { return normal(generator); });
        }

        Dense junction(int n, int rank, std::mt19937 &generator)
        {
            const int half = n / 2;
            auto curvature = [&]
            {
                const Dense x = randomMatrix(half, generator).leftCols(std::min(rank, half));
                Eigen::VectorXd signs = Eigen::VectorXd::Ones(x.cols());
                for (int k = 0; k < signs.size(); k += 3) signs[k] = -1;
                return Dense(x * signs.asDiagonal() * x.transpose() / half);
            };
            Dense j = Dense::Zero(n, n);
            j.topLeftCorner(half, half) = curvature();
            j.bottomRightCorner(half, half) = -curvature();
            j.topRightCorner(half, half) = j.bottomLeftCorner(half, half) = -Dense::Identity(half, half);
            return j;
        }

        template <int N, int W>
        void expectMeasures(const Dense &symmetric, const Dense &general)
        {
            auto tile = [](const Dense &m)
            { return test::tileEntries<N, N, W, float>(std::vector<double>(m.data(), m.data() + m.size())); };
            const std::vector<float> a = tile(symmetric), b = tile(general);
            TeamArena<W> measure{nullptr};
            const SpectralBoundWork<N, W> sizing(measure);
            DeviceBuffer<float> da(a.size()), db(b.size());
            DeviceBuffer<char> workspace(measure.used);
            DeviceBuffer<Measures> out(1);
            da.upload(a), db.upload(b);
            launchClusters<W>(measureKernel<N, W>, 1, nullptr, da.data(), db.data(), workspace.data(), out.data());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const Measures got = out.download()[0];
            if constexpr (!Team<W>::Cluster)
            {
                const Eigen::VectorXd eigenvalues = symmetric.selfadjointView<Eigen::Lower>().eigenvalues();
                EXPECT_EQ(got.negative_eigenvalues, (eigenvalues.array() < 0).count()) << N << " on " << W;
                EXPECT_EQ(got.determinant_sign, general.determinant() < 0 ? -1 : 1) << N << " on " << W;
            }
            const double norm = Eigen::JacobiSVD<Eigen::MatrixXd>(general.cwiseAbs()).singularValues()[0];
            EXPECT_GE(got.spectral_bound, norm * (1 - 1e-6)) << N << " on " << W;
            EXPECT_LE(got.spectral_bound, 1.02 * norm) << N << " on " << W;
            EXPECT_EQ(got.largest_lane, W - 1);
        }

        template <int N, int W>
        void expectAll()
        {
            std::mt19937 generator(N + W);
            for (int rank : {0, N / 8, N / 2})
            {
                const Dense general = Dense::Identity(N, N) + 0.3 * randomMatrix(N, generator);
                expectMeasures<N, W>(junction(N, rank, generator), general);
            }
        }
    } // namespace

    TEST(TeamBlockInertia, MatchesEigen)
    {
        expectAll<14, 128>();
        expectAll<36, 128>();
        expectAll<72, 128>();
        expectAll<74, 256>();
        expectAll<144, 256>();
        expectAll<144, 512>();
    }

    TEST(TeamBlockInertia, ClustersReduceAcrossBlocks)
    {
        if (!deviceHasClusters()) GTEST_SKIP() << "this GPU has no thread-block clusters";
        expectAll<72, 4 * kBlockTeamLanes>();
    }
} // namespace sre
