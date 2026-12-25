#include "sre/chain/chain_steps.cuh"

#include "view_fold_checks.hpp"

#include <gtest/gtest.h>

namespace sre
{
    namespace
    {
        template <class Step, int Rho, int Depth, int Padding>
        void expectMatchesDense()
        {
            constexpr double kTolerance = 1e-9;
            test::expectFoldMatchesDense<Step, double, 3, Rho, Depth, Padding, 1>(kTolerance);
        }

        template <class Step>
        void expectChainMatchesDense()
        {
            expectMatchesDense<Step, 2, 2, 1>();
            expectMatchesDense<Step, 2, 7, 1>();
            expectMatchesDense<Step, 3, 9, 1>();
            expectMatchesDense<Step, 4, 11, 1>();
            expectMatchesDense<Step, 6, 13, 8>();
            expectMatchesDense<Step, 6, 16, 1>();
        }

        TEST(BandedViewChain, ResolventMatchesDenseViewSolve) { expectChainMatchesDense<ResolventStep>(); }

        TEST(BandedViewChain, RiccatiKalmanMatchesDenseViewSolve) { expectChainMatchesDense<RiccatiKalmanStep>(); }
    } // namespace
} // namespace sre
