#include "sre/chain/chain_steps.cuh"
#include "sre/collocation/collocation_operator.cuh"
#include "sre/lattice/spectral_riccati_lattice.cuh"
#include "sre/mapping/grid_mapping.cuh"
#include "sre/runtime/batch_storage.hpp"

#include "../support/ltv_problem.hpp"
#include "../support/reference_transform.cuh"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <vector>

namespace sre
{
    namespace
    {
        double norm(const std::vector<double> &v)
        {
            double sum = 0;
            for (double x : v) sum += x * x;
            return std::sqrt(sum);
        }

        template <int N, int Rho, int Depth, class Step, class Real = double>
        double firstSweepResidual(int s, double variation, double horizon, bool filter = false)
        {
            constexpr int Pair = 2 * N;
            const std::vector<test::LtvProblem<N>> problems = {test::LtvProblem<N>(1, horizon, variation),
                                                               test::LtvProblem<N>(2, horizon, variation)};
            const int batch = int(problems.size());
            const test::ReferenceTransform transform(s, Rho);
            const test::BatchData<N> data(problems, transform.get_rule().nodes);
            DeviceBuffer<double> hamiltonians(data.hamiltonians.size()), forcing(data.forcing.size()),
                horizons(data.horizons.size()), terminal(data.terminal_hessians.size()), anchors(data.anchors.size());
            hamiltonians.upload(data.hamiltonians);
            forcing.upload(data.forcing);
            horizons.upload(data.horizons);
            terminal.upload(data.terminal_hessians);
            anchors.upload(data.anchors);

            const BatchStorage<CollocationScratch<N>> scratch(CollocationScratch<N>{s}, batch);
            const CollocationOperator<N> collocation{s, hamiltonians.data(), horizons.data(), terminal.data(),
                                                     scratch.get_arrays()};
            const SpectralRiccatiLattice<N, Rho, Depth, Step, Real> storage(transform.get_geometry(), batch);
            const auto lattice = storage.phases(hamiltonians.data(), horizons.data(), terminal.data(), filter);
            const std::size_t count = std::size_t(batch) * Pair * s;
            DeviceBuffer<double> rhs(count), rates(count), image(count), overwritten(count);
            GridMapping map(batch, transform);
            map.on(nullptr, {},
                   [&]
                   {
                       collocation.rightHandSide(map, forcing.data(), anchors.data(), rhs.data());
                       lattice.factor(map);
                       lattice.apply(map, rhs.data(), rates.data());
                       collocation.apply(map, rates.data(), image.data());
                   });
            SRE_CUDA(cudaDeviceSynchronize());
            std::vector<double> r = rhs.download(), c = image.download(), difference(count);
            for (std::size_t e = 0; e < count; ++e) difference[e] = r[e] - c[e];

            overwritten.upload(r);
            map.on(nullptr, {},
                   [&]
                   {
                       lattice.apply(map, overwritten.data(), overwritten.data());
                       collocation.apply(map, overwritten.data(), overwritten.data());
                   });
            EXPECT_EQ(overwritten.download(), c);
            return norm(difference) / norm(r);
        }
    } // namespace

    TEST(LatticePreconditioner, ConstantDataFirstSweepIsExactWithDeepViews)
    {
        const double residual = firstSweepResidual<4, 1, 12, ResolventStep>(32, 0.0, 2.0);
        std::printf("constant data, s = 32, s_j = 12: %.3e\n", residual);
        EXPECT_LT(residual, 1e-12);
    }

    TEST(LatticePreconditioner, SinglePrecisionFloor)
    {
        constexpr double kSingleFloor = 1e-5;
        for (int s : {32, 128})
        {
            const double r = firstSweepResidual<4, 2, 8, ResolventStep, float>(s, 0.5, 2.0);
            std::printf("float lattice, s = %d, rho 2: %.3e\n", s, r);
            EXPECT_LT(r, kSingleFloor);
        }
    }

    // High-dimensional states factor and sweep on multi-warp block teams while matching the warp-team FP32 residual
    // floor.
    TEST(LatticePreconditioner, BlockTeamsKeepTheSinglePrecisionFloor)
    {
        constexpr double kSingleFloor = 1e-5;
        const double r = firstSweepResidual<36, 2, 8, ResolventStep, float>(64, 0.5, 2.0, true);
        const double d = firstSweepResidual<36, 2, 8, ResolventStep>(64, 0.5, 2.0, true);
        std::printf("36 states, s = 64: float %.3e, FP64 %.3e\n", r, d);
        EXPECT_LT(std::abs(r - d), kSingleFloor);
    }

    // Storing near-identity transitions F_j = I_n + tau_j A_breve_j incrementally keeps the double-float rounding floor
    // near 1e-14 even at s = 2048.
    TEST(LatticePreconditioner, DoubleFloatFloor)
    {
        constexpr double kDoubleFloatFloor = 1e-14;
        for (int s : {32, 512, 2048})
        {
            const double r = firstSweepResidual<4, 2, 8, ResolventStep, DoubleFloat>(s, 0.5, 2.0);
            const double d = firstSweepResidual<4, 2, 8, ResolventStep>(s, 0.5, 2.0);
            const double c = firstSweepResidual<4, 1, 12, ResolventStep, DoubleFloat>(s, 0.0, 2.0);
            std::printf("double-float lattice, s = %d: rho 2 %.3e (FP64 %.3e), constant data %.3e\n", s, r, d, c);
            EXPECT_LT(std::abs(r - d), kDoubleFloatFloor);
            EXPECT_LT(c, kDoubleFloatFloor);
        }
    }

    TEST(LatticePreconditioner, FirstSweepConvergesInStagesAndResolution)
    {
        constexpr double kRateFraction = 0.8;
        double previous[3] = {0, 0, 0};
        for (int s : {8, 16, 32, 64, 128})
        {
            const double r1 = firstSweepResidual<4, 1, 8, ResolventStep>(s, 0.5, 2.0);
            const double r2 = firstSweepResidual<4, 2, 8, ResolventStep>(s, 0.5, 2.0);
            const double r3 = firstSweepResidual<4, 3, 8, ResolventStep>(s, 0.5, 2.0);
            const double k2 = firstSweepResidual<4, 2, 8, RiccatiKalmanStep>(s, 0.5, 2.0);
            std::printf("s = %4d  rho 1: %.3e  rho 2: %.3e  rho 3: %.3e  (rho 2 Riccati-Kalman: %.3e)\n", s, r1, r2, r3,
                        k2);
            EXPECT_NEAR(k2, r2, 1e-9 + 1e-6 * r2);
            if (s == 128)
            {
                EXPECT_GT(previous[0] / r1, kRateFraction * 4);
                EXPECT_GT(previous[1] / r2, kRateFraction * 16);
                EXPECT_GT(previous[2] / r3, kRateFraction * 64);
            }
            previous[0] = r1;
            previous[1] = r2;
            previous[2] = r3;
        }
    }

    TEST(LatticePreconditioner, WarpTeamsKeepExactnessAndRates)
    {
        constexpr int Wide = 6;
        constexpr double kRateFraction = 0.8;
        const double constant = firstSweepResidual<Wide, 1, 12, RiccatiKalmanStep>(32, 0.0, 2.0, true);
        std::printf("6 states, constant data, s = 32, s_j = 12: %.3e\n", constant);
        EXPECT_LT(constant, 1e-12);
        double previous[3] = {0, 0, 0};
        for (int s : {16, 32, 64})
        {
            const double r1 = firstSweepResidual<Wide, 1, 8, ResolventStep>(s, 0.5, 2.0, true);
            const double r2 = firstSweepResidual<Wide, 2, 8, ResolventStep>(s, 0.5, 2.0, true);
            const double r3 = firstSweepResidual<Wide, 3, 8, ResolventStep>(s, 0.5, 2.0, true);
            const double k2 = firstSweepResidual<Wide, 2, 8, RiccatiKalmanStep>(s, 0.5, 2.0, true);
            std::printf("6 states, s = %3d  rho 1: %.3e  rho 2: %.3e  rho 3: %.3e  (rho 2 Riccati-Kalman: %.3e)\n", s,
                        r1, r2, r3, k2);
            EXPECT_NEAR(k2, r2, 1e-9 + 1e-6 * r2);
            if (s == 64)
            {
                EXPECT_GT(previous[0] / r1, kRateFraction * 4);
                EXPECT_GT(previous[1] / r2, kRateFraction * 16);
                EXPECT_GT(previous[2] / r3, kRateFraction * 64);
            }
            previous[0] = r1;
            previous[1] = r2;
            previous[2] = r3;
        }
    }
} // namespace sre
