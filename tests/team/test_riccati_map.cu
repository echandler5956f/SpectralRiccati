#include "sre/runtime/cuda_check.hpp"
#include "sre/runtime/device_buffer.hpp"
#include "sre/team/team_triple.cuh"

#include "../support/tile_layout.hpp"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace sre
{
    namespace
    {
        using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

        // GradedView pairs heavy coordinates (with unpenalized position) against light ones so authority and cost
        // scales span ten orders of magnitude across rows.
        struct GradedView
        {
            Dense increment, covariance, curvature, terminal;

            GradedView(int states, unsigned seed)
            {
                constexpr int Heavy = 6;
                constexpr double kDuration = 1e-3, kHeaviest = 30, kLightest = 1e-2;
                const int n = states / 2, light = n - Heavy;
                std::mt19937 generator(seed);
                std::normal_distribution<double> normal;
                Eigen::VectorXd scale(n), weights = Eigen::VectorXd::Constant(states, 10.0);
                for (int i = 0; i < n; ++i)
                    scale[i] = std::sqrt(i < Heavy ? kHeaviest : std::pow(kLightest, double(i - Heavy) / (light - 1)));
                Dense coupling = Dense::Identity(n, n);
                for (int r = 0; r < n; ++r)
                    for (int c = 0; c < r; ++c) coupling(r, c) = 0.5 * normal(generator) / std::sqrt(n);
                const Dense mass = scale.asDiagonal() * coupling * coupling.transpose() * scale.asDiagonal();
                const Dense actuation = mass.inverse().rightCols(light);
                const Dense authority = 10 * kDuration * actuation * actuation.transpose();
                covariance.resize(states, states);
                covariance << authority * kDuration * kDuration / 3, authority * kDuration / 2,
                    authority * kDuration / 2, authority;
                increment = Dense::Zero(states, states);
                increment.topRightCorner(n, n) = kDuration * Dense::Identity(n, n);
                for (int e = 0; e < n * states; ++e)
                    increment(n + e / states, e % states) = 3 * kDuration * normal(generator) / std::sqrt(states);
                weights.segment(0, 3).setZero();
                weights.segment(3, 3).setConstant(5e3);
                weights.segment(Heavy, light).setConstant(0.1);
                terminal = weights.asDiagonal();
                curvature = kDuration * terminal;
            }

            Dense step(const Dense &p) const
            {
                const int n = int(p.rows());
                const Dense identity = Dense::Identity(n, n), transition = identity + increment;
                const Dense next =
                    curvature + transition.transpose() * p * (identity + covariance * p).fullPivLu().solve(transition);
                return (next + next.transpose()) / 2;
            }
        };

        template <int N, int W>
        __global__ void __launch_bounds__(W)
            riccatiKernel(float *increment, float *covariance, float *curvature, float *hessian, char *workspace)
        {
            extern __shared__ __align__(16) char scratch[];
            const Team<W> team{int(threadIdx.x), 0xffffffffu, scratch};
            TeamArena<W> arena{workspace};
            MergeWork<float, N, W> work(arena);
            teamRiccatiMap<float, N, W>(team, TripleTiles<float, N, W>{{increment}, {covariance}, {curvature}},
                                        {hessian}, work);
        }

        Dense rounded(const Dense &a) { return a.cast<float>().cast<double>(); }

        double gradedError(const Dense &p, const Dense &expected)
        {
            double worst = 0;
            for (int r = 0; r < p.rows(); ++r)
                for (int c = 0; c < p.cols(); ++c)
                {
                    const double scale = std::sqrt(expected(r, r) * expected(c, c));
                    if (scale > 0) worst = std::max(worst, std::abs(p(r, c) - expected(r, c)) / scale);
                }
            return worst;
        }

        template <int N, int W>
        void expectGradedAccuracy()
        {
            constexpr int Warmup = 100;
            constexpr double kTolerance = 2e-6;
            GradedView view(N, N);
            view.increment = rounded(view.increment), view.covariance = rounded(view.covariance);
            view.curvature = rounded(view.curvature);
            Dense p = view.terminal;
            for (int k = 0; k < Warmup; ++k) p = view.step(p);
            p = rounded(p);
            auto tile = [](const Dense &m)
            { return test::tileEntries<N, N, W, float>(std::vector<double>(m.data(), m.data() + m.size())); };
            DeviceBuffer<float> increment(tile(view.increment)), covariance(tile(view.covariance)),
                curvature(tile(view.curvature)), hessian(tile(p));
            TeamArena<W> measure{nullptr};
            const MergeWork<float, N, W> sizing(measure);
            DeviceBuffer<char> workspace(measure.used);
            riccatiKernel<N, W><<<1, W, blockTeamScratch(W)>>>(increment.data(), covariance.data(), curvature.data(),
                                                               hessian.data(), workspace.data());
            SRE_CUDA(cudaDeviceSynchronize());
            const std::vector<double> got = test::denseEntries<N, N, W>(hessian.download());
            EXPECT_LT(gradedError(Eigen::Map<const Dense>(got.data(), N, N), view.step(p)), kTolerance)
                << N << " states on " << W << " lanes";
        }
    } // namespace

    TEST(RiccatiMap, KeepsLightlyWeightedEntriesAccurate)
    {
        expectGradedAccuracy<26, 32>();
        expectGradedAccuracy<32, 32>();
        expectGradedAccuracy<36, 128>();
        expectGradedAccuracy<70, 256>();
    }
} // namespace sre
