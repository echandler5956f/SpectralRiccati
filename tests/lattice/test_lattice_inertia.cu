#include "sre/chain/chain_steps.cuh"
#include "sre/lattice/spectral_riccati_lattice.cuh"
#include "sre/mapping/grid_mapping.cuh"
#include "sre/runtime/batch_storage.hpp"

#include "../support/morse_oracle.hpp"
#include "../support/reference_transform.cuh"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <vector>

namespace sre
{
    namespace
    {
        using test::InertiaProblem;

        constexpr int kStages = 64;
        constexpr double kDegeneracyMargin = 1e-2;

        template <int N, int Rho, int Depth, class Step, class Real>
        std::vector<long long> latticeMorse(const std::vector<InertiaProblem<N>> &problems, int s)
        {
            const test::ReferenceTransform transform(s, Rho);
            const test::InertiaBatch<N> data(problems, transform.get_rule().nodes);
            DeviceBuffer<double> hamiltonians(data.hamiltonians.size()), horizons(data.horizons.size()),
                terminal(data.terminal_hessians.size());
            hamiltonians.upload(data.hamiltonians);
            horizons.upload(data.horizons);
            terminal.upload(data.terminal_hessians);
            const int batch = int(problems.size());
            const SpectralRiccatiLattice<N, Rho, Depth, Step, Real> storage(transform.get_geometry(), batch);
            const auto lattice = storage.phases(hamiltonians.data(), horizons.data(), terminal.data(), false);
            GridMapping map(batch, transform);
            for (int repeat = 0; repeat < 2; ++repeat) map.on(nullptr, {}, [&] { lattice.factor(map); });
            SRE_CUDA(cudaDeviceSynchronize());
            return download(storage.get_arrays().morse_indices, batch);
        }

        template <int N>
        int stableCollocatedMorse(const InertiaProblem<N> &p, const test::ReferenceRule &rule)
        {
            const int count = test::collocatedMorse(p, rule);
            EXPECT_EQ(test::collocatedMorse(p, rule, -kDegeneracyMargin), count);
            EXPECT_EQ(test::collocatedMorse(p, rule, kDegeneracyMargin), count);
            return count;
        }

        template <int N, int Rho, int Depth, class Step, class Real>
        void expectCollocatedCounts(const char *form)
        {
            const std::vector<InertiaProblem<N>> problems = test::mixedInertiaProblems<N>();
            const test::ReferenceRule rule = test::referenceRule(kStages);
            const std::vector<long long> lattice = latticeMorse<N, Rho, Depth, Step, Real>(problems, kStages);
            std::printf("N = %d, %s:", N, form);
            for (std::size_t b = 0; b < problems.size(); ++b)
            {
                const int collocated = stableCollocatedMorse(problems[b], rule);
                std::printf(" %lld/%d", lattice[b], collocated);
                EXPECT_EQ(lattice[b], collocated) << "problem " << b;
            }
            std::printf(" (lattice/collocated)\n");
        }

        TEST(LatticeInertia, GsrFormsCountTheCollocatedMorseIndex)
        {
            expectCollocatedCounts<2, 2, 2, ResolventStep, float>("resolvent (2, 2) FP32");
            expectCollocatedCounts<6, 2, 2, ResolventStep, float>("resolvent (2, 2) FP32");
            expectCollocatedCounts<8, 2, 2, ResolventStep, float>("resolvent (2, 2) FP32");
        }

        TEST(LatticeInertia, EveryFormAndPrecisionCounts)
        {
            expectCollocatedCounts<6, 2, 2, RiccatiKalmanStep, float>("Riccati-Kalman (2, 2) FP32");
            expectCollocatedCounts<6, 3, 8, ResolventStep, double>("resolvent (3, 8) FP64");
            expectCollocatedCounts<6, 2, 2, ResolventStep, double>("resolvent (2, 2) FP64");
            expectCollocatedCounts<2, 2, 2, ResolventStep, double>("resolvent (2, 2) FP64");
            expectCollocatedCounts<6, 2, 2, ResolventStep, DoubleFloat>("resolvent (2, 2) double-float");
        }

        // Scaling state curvature by c and control authority by 1 / c leaves the Morse index invariant. Separating P_j
        // and Sigma_j by eight decades exercises symplectic balancing of the scan junction block.
        TEST(LatticeInertia, CountIgnoresTheCostsScale)
        {
            constexpr int N = 6;
            const std::vector<InertiaProblem<N>> problems = test::mixedInertiaProblems<N>();
            const std::vector<long long> reference = latticeMorse<N, 2, 2, ResolventStep, float>(problems, kStages);
            for (double scale : {1e-4, 1e4})
            {
                std::vector<InertiaProblem<N>> scaled;
                for (const InertiaProblem<N> &p : problems)
                    scaled.push_back({[p, scale](double c)
                                      {
                                          test::HamiltonianBlocks<N> h = p.at(c);
                                          h.authority = (1.0 / scale) * h.authority;
                                          h.curvature = scale * h.curvature;
                                          return h;
                                      },
                                      p.tau, scale * p.terminal_hessian});
                const std::vector<long long> counts = latticeMorse<N, 2, 2, ResolventStep, float>(scaled, kStages);
                EXPECT_EQ(counts, reference) << "scale " << scale;
            }
        }

        // A NaN at normalized time bad propagates backward through P_j across all earlier views, varying how many
        // views contribute kNonFiniteMorse.
        TEST(LatticeInertia, FlagsAnyNumberOfNonFiniteViews)
        {
            constexpr int N = 2, Stages = 400;
            constexpr double kNodeWindow = 0.005;
            const InertiaProblem<N> finite = test::shiftedLtv<N>(1, 2.0, 0.0);
            std::vector<InertiaProblem<N>> problems;
            for (double bad = 0.25; bad < 1.0; bad += 0.01)
                problems.push_back({[finite, bad](double c)
                                    {
                                        test::HamiltonianBlocks<N> h = finite.at(c);
                                        if (std::abs(c - bad) < kNodeWindow) h.curvature = std::nan("") * h.curvature;
                                        return h;
                                    },
                                    finite.tau, finite.terminal_hessian});
            for (long long index : latticeMorse<N, 2, 2, ResolventStep, float>(problems, Stages))
                EXPECT_TRUE(nonFiniteMorse(index)) << index;
        }

        // Oscillators with w tau_j > pi / 2 place focal points strictly inside inter-node views. Determinant sign
        // parity on F_j recovers the interior count that the boundary junctions alone would miss.
        template <int N>
        void expectViewInteriorCounts(const std::vector<double> &frequencies)
        {
            constexpr int Stages = 16;
            const test::ReferenceRule rule = test::referenceRule(Stages);
            const std::vector<InertiaProblem<N>> problems = {test::oscillators<N>(frequencies, 1.0),
                                                             test::rotatedOscillators<N>(frequencies, 1.0, 7),
                                                             test::rotatedOscillators<N>(frequencies, 1.0, 8)};
            const int expected = test::oscillatorMorse(frequencies, 1.0);
            const std::vector<long long> lattice = latticeMorse<N, 2, 2, ResolventStep, float>(problems, Stages);
            std::printf("N = %d, s = 16, views with conjugate points:", N);
            for (std::size_t b = 0; b < problems.size(); ++b)
            {
                EXPECT_EQ(stableCollocatedMorse(problems[b], rule), expected);
                std::printf(" %lld/%d", lattice[b], expected);
                EXPECT_EQ(lattice[b], expected) << "problem " << b;
            }
            std::printf(" (lattice/analytic)\n");
        }

        TEST(LatticeInertia, ViewInteriorConjugatePointsCountByParity)
        {
            expectViewInteriorCounts<2>({3.0, 26.0});
            expectViewInteriorCounts<6>({2.0, 4.0, 6.0, 8.0, 9.0, 26.0});
        }

        TEST(LatticeInertia, BlockTeamsCountConjugatePoints)
        {
            std::vector<double> frequencies = {4.0, 9.0, 26.0};
            while (frequencies.size() < 36) frequencies.push_back(0.04 * double(frequencies.size()));
            expectViewInteriorCounts<36>(frequencies);
        }

        template <int N>
        void expectOneStepAcrossTheFirstCrossing(unsigned seed, double horizon)
        {
            constexpr int kBisections = 34;
            constexpr double kWindow = 1e-3;
            const test::ReferenceRule rule = test::referenceRule(kStages);
            double low = 0.0, high = 20.0;
            ASSERT_EQ(test::collocatedMorse(test::shiftedLtv<N>(seed, horizon, low), rule), 0);
            ASSERT_GE(test::collocatedMorse(test::shiftedLtv<N>(seed, horizon, high), rule), 1);
            for (int i = 0; i < kBisections; ++i)
            {
                const double mid = 0.5 * (low + high);
                (test::collocatedMorse(test::shiftedLtv<N>(seed, horizon, mid), rule) >= 1 ? high : low) = mid;
            }
            const double crossing = 0.5 * (low + high), unit = std::max(1.0, crossing);
            std::vector<double> offsets;
            for (int e = 1; e <= 8; ++e)
            {
                offsets.push_back(-unit * std::pow(10.0, -e));
                offsets.push_back(unit * std::pow(10.0, -e));
            }
            std::vector<InertiaProblem<N>> problems;
            for (double d : offsets) problems.push_back(test::shiftedLtv<N>(seed, horizon, crossing + d));
            const std::vector<long long> lattice = latticeMorse<N, 2, 2, ResolventStep, float>(problems, kStages);
            double inside = 0.0;
            for (std::size_t i = 0; i < offsets.size(); ++i)
            {
                const int expected = offsets[i] > 0 ? 1 : 0;
                if (lattice[i] != expected) inside = std::max(inside, std::abs(offsets[i]) / unit);
                if (std::abs(offsets[i]) >= kWindow * unit) EXPECT_EQ(lattice[i], expected) << "offset " << offsets[i];
                EXPECT_TRUE(lattice[i] == 0 || lattice[i] == 1) << "offset " << offsets[i];
            }
            std::printf("N = %d: collocated crossing sigma_1 = %.9f; FP32 lattice count differs up to %.0e relative\n",
                        N, crossing, inside);
        }

        TEST(LatticeInertia, FloatCountStepsOnceNearACrossing)
        {
            expectOneStepAcrossTheFirstCrossing<2>(3, 4.0);
            expectOneStepAcrossTheFirstCrossing<6>(4, 4.0);
        }
    } // namespace
} // namespace sre
