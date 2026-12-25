#include "sre/chain/chain_steps.cuh"
#include "sre/runtime/device_buffer.hpp"
#include "sre/team/team_launch.cuh"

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

        std::vector<double> randomHamiltonian(std::mt19937 &generator)
        {
            std::normal_distribution<double> normal(0.0, 0.5 / std::sqrt(double(N)));
            std::vector<double> h(HamiltonianSize<N>);
            for (int e = 0; e < N * N; ++e) h[e] = normal(generator);
            for (int block = 1; block < 3; ++block)
                for (int r = 0; r < N; ++r)
                    for (int c = 0; c <= r; ++c)
                        h[block * N * N + r * N + c] = h[block * N * N + c * N + r] = normal(generator);
            return h;
        }

        template <class Step, class Real>
        __global__ void __launch_bounds__(kBlockLanes)
            stepKernel(const Real *h, const Real *g, char *workspace, Real *out)
        {
            extern __shared__ __align__(16) char scratch[];
            TeamArena<kBlockLanes> arena{workspace};
            typename Step::template Work<Real, N, kBlockLanes> work(arena);
            Step::apply(Team<kBlockLanes>{int(threadIdx.x), 0xffffffffu, scratch},
                        HamiltonianView<N, const Real, kBlockLanes>{{h}}, DenseReturnPath<N, Real, kBlockLanes>{{{g}}},
                        work, HamiltonianView<N, Real, kBlockLanes>{{out}});
        }

        using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        Dense hamiltonian(const std::vector<double> &h)
        {
            const Eigen::Map<const Dense> a(h.data(), N, N), n(h.data() + N * N, N, N), q(h.data() + 2 * N * N, N, N);
            Dense out(2 * N, 2 * N);
            out << a, -n, -q, -a.transpose();
            return out;
        }

        Dense denseStep(const std::vector<double> &h, const std::vector<double> &g)
        {
            const Dense hd = hamiltonian(h);
            return (Dense::Identity(2 * N, 2 * N) + hd * hamiltonian(g)).partialPivLu().solve(hd);
        }

        template <class Step, class Real>
        void expectBlockStepMatchesDenseSolve()
        {
            std::mt19937 generator(5);
            const std::vector<double> h = randomHamiltonian(generator), g = randomHamiltonian(generator);
            const Dense expected = denseStep(h, g);

            TeamArena<kBlockLanes> measure{nullptr};
            typename Step::template Work<Real, N, kBlockLanes> sizing(measure);
            DeviceBuffer<char> workspace(measure.used);
            DeviceBuffer<Real> dh(h.size()), dg(g.size()), dout(h.size());
            dh.upload(std::vector<Real>(h.begin(), h.end()));
            dg.upload(std::vector<Real>(g.begin(), g.end()));
            stepKernel<Step, Real>
                <<<1, kBlockLanes, kBlockTeamScratch>>>(dh.data(), dg.data(), workspace.data(), dout.data());
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
            const std::vector<Real> got = dout.download();
            const Dense error = hamiltonian(std::vector<double>(got.begin(), got.end())) - expected;
            EXPECT_LT(error.norm() / expected.norm(), toleranceFor<Real>);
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
