#include "sre/banded/depth_bound_table.hpp"
#include "sre/banded/depth_certificate.cuh"
#include "sre/cpu/team/vector_norms.hpp"

#include "banded/banded_spectral_riccati_checks.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace sre
{
    namespace
    {
        template <class Real, int N, int Rho, int Depth, int W>
        int certifiedCandidate(const test::BandedView &v, const std::vector<float> &bounds)
        {
            using Certificate = DepthCertificate<N, Rho, Depth>;
            struct Work
            {
                TeamMatrix<Real, Rho * 3 * N, N, W> modes;
                typename Certificate::template Work<W> certificate;
                explicit Work(TeamArena<W> &arena) : modes(arena), certificate(arena) {}
            };
            const auto work = std::make_unique<test::HostWork<Work, W>>();
            const LocalModes<Real, N, Rho, W> modes{(*work)->modes.tile()};
            test::loadModes(v, modes);
            const LocalModes<const Real, N, Rho, W> local = modes;
            const cpu::UpwardRounding upward;
            return Certificate::candidate(Team<W>{0}, {bounds.data()}, local, Real(v.tau), (*work)->certificate);
        }

        template <class Real, int N, int Rho, int Depth>
        void expectDepthsOfOneLane()
        {
            constexpr int kTrials = 60;
            const std::vector<float> bounds = depthBoundTable({{Rho, Depth}});
            int same = 0, shallowest = Depth, deepest = 0;
            for (int trial = 0; trial < kTrials; ++trial)
            {
                const double stiffness = std::pow(10.0, -4 + 5.0 * trial / kTrials);
                test::BandedView v = test::makeBandedView(N, Rho, stiffness, test::Curvature::Indefinite, trial);
                // Skewing state-to-costate scaling by 300x makes an unbalanced Frobenius norm overestimate the spectral
                // radius by two orders of magnitude.
                for (test::Dense &h : v.modes) h.topRightCorner(N, N) *= 300, h.bottomLeftCorner(N, N) /= 300;
                const int expected = certifiedCandidate<Real, N, Rho, Depth, 1>(v, bounds),
                          got = certifiedCandidate<Real, N, Rho, Depth, kVectorThread>(v, bounds);
                EXPECT_NEAR(got, expected, 1) << "stiffness " << stiffness;
                same += got == expected;
                shallowest = std::min(shallowest, got);
                deepest = std::max(deepest, got);
            }
            EXPECT_GE(same, kTrials - 1);
            EXPECT_LT(shallowest, deepest);
        }

        TEST(VectorCertificate, FloatDepthsMatchOneLane)
        {
            expectDepthsOfOneLane<float, 14, 2, 16>();
            expectDepthsOfOneLane<float, 5, 3, 16>();
            expectDepthsOfOneLane<float, 4, 5, 24>();
        }
        TEST(VectorCertificate, DoubleDepthsMatchOneLane) { expectDepthsOfOneLane<double, 4, 2, 16>(); }
    } // namespace
} // namespace sre
