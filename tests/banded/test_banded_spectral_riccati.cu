#include "banded_spectral_riccati_checks.hpp"

#include <gtest/gtest.h>

namespace sre
{
    namespace
    {
        template <int Rho, int Depth>
        void expectMatchesDense()
        {
            constexpr double kTolerance = 1e-9;
            test::expectClosureMatchesDense<double, 3, Rho, Depth, 1>(kTolerance);
        }

        TEST(BandedSpectralRiccati, MatchesDenseViewSolve)
        {
            expectMatchesDense<2, 2>();
            expectMatchesDense<2, 7>();
            expectMatchesDense<3, 9>();
            expectMatchesDense<4, 11>();
            expectMatchesDense<6, 13>();
            expectMatchesDense<6, 16>();
        }
    } // namespace
} // namespace sre
