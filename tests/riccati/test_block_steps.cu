#include "sre/riccati/spectral_riccati.cuh"
#include "sre/runtime/device_buffer.hpp"
#include "sre/team/team_launch.cuh"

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
        constexpr int kBlockLanes = 512;
        constexpr int N = 72;
        constexpr double kDoubleTolerance = 1e-11;
        constexpr double kFloatTolerance = 1e-4;

        template <class Real>
        constexpr double toleranceFor = std::is_same_v<Real, double> ? kDoubleTolerance : kFloatTolerance;

        using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        Dense randomSymmetric(std::mt19937 &generator)
        {
            std::normal_distribution<double> normal(0.0, 0.5 / std::sqrt(double(N)));
            Dense s(2 * N, 2 * N);
            for (int r = 0; r < 2 * N; ++r)
                for (int c = 0; c <= r; ++c) s(r, c) = s(c, r) = normal(generator);
            return s;
        }

        template <class Step, class Real>
        __global__ void __launch_bounds__(kBlockLanes)
            stepKernel(const Real *hamiltonian, const Real *path, char *workspace, Real *out)
        {
            extern __shared__ __align__(16) char scratch[];
            TeamArena<kBlockLanes> arena{workspace};
            Step step(arena);
            step.apply(Team<kBlockLanes>{int(threadIdx.x), 0xffffffffu, scratch}, {hamiltonian}, {path}, {out});
        }

        // Multiplying (26) on the right by -J gives -H_breve J = (I + (-H J)(J G))^{-1} (-H J).
        Dense denseStep(const Dense &hamiltonian, const Dense &path)
        {
            const Dense resolvent = Dense::Identity(2 * N, 2 * N) + hamiltonian * path;
            return resolvent.partialPivLu().solve(hamiltonian);
        }

        template <template <int, class, int> class Step, class Real>
        void expectBlockStepMatchesDenseSolve()
        {
            std::mt19937 generator(5);
            const Dense hamiltonian = randomSymmetric(generator), path = randomSymmetric(generator);
            const auto tile = [](const Dense &a)
            {
                return test::tileEntries<2 * N, 2 * N, kBlockLanes, Real>(
                    std::vector<double>(a.data(), a.data() + a.size()));
            };

            TeamArena<kBlockLanes> measure{nullptr};
            const Step<N, Real, kBlockLanes> sizing(measure);
            DeviceBuffer<char> workspace(measure.used);
            const DeviceBuffer<Real> device_hamiltonian(tile(hamiltonian)), device_path(tile(path));
            DeviceBuffer<Real> out(test::TileEntries<2 * N, 2 * N, kBlockLanes, Real>);
            stepKernel<Step<N, Real, kBlockLanes>, Real><<<1, kBlockLanes, kBlockTeamScratch>>>(
                device_hamiltonian.data(), device_path.data(), workspace.data(), out.data());
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
            const std::vector<double> got = test::denseEntries<2 * N, 2 * N, kBlockLanes>(out.download());
            const Dense expected = denseStep(hamiltonian, path);
            EXPECT_LT((Eigen::Map<const Dense>(got.data(), 2 * N, 2 * N) - expected).norm() / expected.norm(),
                      toleranceFor<Real>);
        }

        TEST(BlockSteps, ResolventMatchesDenseSolve)
        {
            expectBlockStepMatchesDenseSolve<ResolventStep, double>();
            expectBlockStepMatchesDenseSolve<ResolventStep, float>();
        }

        TEST(BlockSteps, RiccatiKalmanMatchesDenseSolve)
        {
            expectBlockStepMatchesDenseSolve<RiccatiKalmanStep, double>();
            expectBlockStepMatchesDenseSolve<RiccatiKalmanStep, float>();
        }
    } // namespace
} // namespace sre
