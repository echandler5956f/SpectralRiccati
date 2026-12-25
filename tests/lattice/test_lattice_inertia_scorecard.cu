#include "sre/chain/chain_steps.cuh"
#include "sre/lattice/spectral_riccati_lattice.cuh"
#include "sre/mapping/grid_mapping.cuh"
#include "sre/runtime/batch_storage.hpp"

#include "../support/morse_oracle.hpp"
#include "../support/reference_transform.cuh"

#include <gtest/gtest.h>

#include <cstdio>
#include <vector>

namespace sre
{
    namespace
    {
        using test::InertiaProblem;
        constexpr int N = 14;

        template <int Rho, int Depth, class Step>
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
            const SpectralRiccatiLattice<N, Rho, Depth, Step, float> storage(transform.get_geometry(), batch);
            const auto lattice = storage.phases(hamiltonians.data(), horizons.data(), terminal.data(), false);
            GridMapping map(batch, transform);
            for (int repeat = 0; repeat < 2; ++repeat) map.on(nullptr, {}, [&] { lattice.factor(map); });
            SRE_CUDA(cudaDeviceSynchronize());
            return download(storage.get_arrays().morse_indices, batch);
        }

        // All fourteen frequencies satisfy w tau_j < pi / 2 even at s = 14, so 14 stages resolve the exact
        // continuous-time Morse index.
        std::vector<double> frequencies(double scale)
        {
            std::vector<double> out;
            for (int i = 0; i < N; ++i) out.push_back(scale * (0.5 + 0.6 * i));
            return out;
        }

        template <int Stages, int Rho, int Depth, class Step>
        void expectScorecardCounts(const char *form)
        {
            std::vector<InertiaProblem<N>> problems;
            std::vector<int> expected;
            for (double scale : {0.3, 0.7, 1.0})
            {
                problems.push_back(test::oscillators<N>(frequencies(scale), 1.0));
                expected.push_back(test::oscillatorMorse(frequencies(scale), 1.0));
            }
            if constexpr (Stages <= 14)
            {
                const test::ReferenceRule rule = test::referenceRule(Stages);
                for (std::size_t b = 0; b < problems.size(); ++b)
                    EXPECT_EQ(test::collocatedMorse(problems[b], rule), expected[b]);
                for (double shift : {0.0, 3.0, 12.0})
                {
                    problems.push_back(test::shiftedLtv<N>(unsigned(shift) + 1, 1.0, shift));
                    expected.push_back(test::collocatedMorse(problems.back(), rule));
                }
            }
            const std::vector<long long> lattice = latticeMorse<Rho, Depth, Step>(problems, Stages);
            std::printf("(%d, %d, %d) %s:", Stages, Rho, Depth, form);
            for (std::size_t b = 0; b < problems.size(); ++b)
            {
                std::printf(" %lld/%d", lattice[b], expected[b]);
                EXPECT_EQ(lattice[b], expected[b]) << "problem " << b;
            }
            std::printf(" (lattice/expected)\n");
        }

        TEST(LatticeInertiaScorecard, DeepViewsAtFourteenStages)
        {
            expectScorecardCounts<14, 6, 128, ResolventStep>("resolvent");
            expectScorecardCounts<14, 6, 128, RiccatiKalmanStep>("Riccati-Kalman");
        }

        TEST(LatticeInertiaScorecard, ShallowViewsAtTwoHundredFortyStages)
        {
            expectScorecardCounts<240, 2, 2, ResolventStep>("resolvent");
            expectScorecardCounts<240, 2, 2, RiccatiKalmanStep>("Riccati-Kalman");
        }
    } // namespace
} // namespace sre
