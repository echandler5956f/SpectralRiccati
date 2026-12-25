#include "sre/runtime/device_buffer.hpp"
#include "sre/team/team_inertia.cuh"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr int Size = 7;
        constexpr int Matrices = 96;
        constexpr int kUnwritten = std::numeric_limits<int>::min();

        using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        enum class Kind
        {
            kGeneric,
            kSignedPermutation,
            kSingular
        };
        constexpr int Kinds = 3;

        std::vector<double> testMatrix(Kind kind, int index, std::mt19937 &generator)
        {
            std::normal_distribution<double> normal;
            std::bernoulli_distribution flip;
            std::vector<double> m(std::size_t(Size) * Size);
            for (double &e : m) e = normal(generator);
            if (kind == Kind::kSignedPermutation)
            {
                std::vector<int> columns(Size);
                std::iota(columns.begin(), columns.end(), 0);
                std::shuffle(columns.begin(), columns.end(), generator);
                std::fill(m.begin(), m.end(), 0.0);
                for (int r = 0; r < Size; ++r) m[r * Size + columns[r]] = flip(generator) ? 1.0 : -1.0;
            }
            if (kind == Kind::kSingular)
                for (int r = 0; r < Size; ++r) m[r * Size + index % Size] = 0.0;
            return m;
        }

        Kind kindOf(int index) { return static_cast<Kind>(index % Kinds); }

        int hostSign(std::vector<double> a)
        {
            return teamDeterminantSign(Team<1>{0}, Tile<double, Size, Size>{a.data()});
        }

        __global__ void oneLaneSignKernel(const double *matrices, int *signs)
        {
            double a[Size * Size];
            const int m = int(threadIdx.x);
            for (int e = 0; e < Size * Size; ++e) a[e] = matrices[m * Size * Size + e];
            signs[m] = teamDeterminantSign(Team<1>{0}, Tile<double, Size, Size>{a});
        }
    } // namespace

    TEST(TeamInertia, OneLaneSignMatchesEigen)
    {
        std::mt19937 generator(13);
        for (int t = 0; t < Matrices; ++t)
        {
            std::vector<double> a = testMatrix(kindOf(t), t, generator);
            const double determinant = Eigen::Map<const Dense>(a.data(), Size, Size).determinant();
            EXPECT_EQ(hostSign(a), (determinant > 0) - (determinant < 0)) << "matrix " << t;
        }
    }

    TEST(TeamInertia, OneLaneSignOnDeviceMatchesHost)
    {
        std::mt19937 generator(17);
        std::vector<double> matrices;
        std::vector<int> host(Matrices);
        for (int t = 0; t < Matrices; ++t)
        {
            const std::vector<double> a = testMatrix(kindOf(t), t, generator);
            host[t] = hostSign(a);
            matrices.insert(matrices.end(), a.begin(), a.end());
        }
        for (int sign : {-1, 0, 1}) EXPECT_NE(std::count(host.begin(), host.end(), sign), 0) << "sign " << sign;

        DeviceBuffer<double> da(matrices.size());
        DeviceBuffer<int> ds(Matrices);
        da.upload(matrices);
        ds.upload(std::vector<int>(Matrices, kUnwritten));
        oneLaneSignKernel<<<1, Matrices>>>(da.data(), ds.data());
        const std::vector<int> device = ds.download();
        for (int t = 0; t < Matrices; ++t) EXPECT_EQ(device[t], host[t]) << "matrix " << t;
    }
} // namespace sre
