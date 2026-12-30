#include "sre/cpu/team/vector_team.hpp"

#include "banded/banded_spectral_riccati_checks.hpp"

#include <gtest/gtest.h>

namespace sre
{
    namespace
    {
        template <class Real, int N, int Rho, int Depth>
        void expectMatchesDense()
        {
            constexpr double kTolerance = std::is_same_v<Real, double> ? 1e-9 : 1e-3;
            test::expectClosureMatchesDense<Real, N, Rho, Depth, kVectorThread>(kTolerance);
        }

        TEST(CpuBandedSpectralRiccati, MatchesDenseViewSolve)
        {
            expectMatchesDense<double, 1, 1, 8>();
            expectMatchesDense<double, 1, 2, 16>();
            expectMatchesDense<float, 1, 2, 9>();
            expectMatchesDense<double, 2, 3, 7>();
            expectMatchesDense<double, 3, 1, 2>();
            expectMatchesDense<double, 3, 1, 9>();
            expectMatchesDense<double, 3, 2, 2>();
            expectMatchesDense<double, 3, 2, 16>();
            expectMatchesDense<double, 3, 4, 11>();
            expectMatchesDense<double, 5, 6, 16>();
            expectMatchesDense<float, 3, 3, 9>();
            expectMatchesDense<float, 14, 2, 16>();
            expectMatchesDense<float, 9, 3, 8>();
            expectMatchesDense<double, 40, 2, 4>();
        }

        // Starting superblock condensation below the top level must match a standalone dense solve truncated at that
        // certified depth.
        TEST(CpuBandedSpectralRiccati, CertifiedDepthMatchesShallowerView)
        {
            constexpr int N = 3, Rho = 2, Depth = 16;
            const test::BandedView v = test::makeBandedView(N, Rho, 1.0, test::Curvature::Indefinite, 5);
            for (int depth : {2, 5, 11})
                test::expectClosure(test::condensedClosure<double, N, Rho, Depth, kVectorThread>(v, depth - 1),
                                    test::denseClosure(v, depth), v.tau, 1e-9);
        }
    } // namespace
} // namespace sre
