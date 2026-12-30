#include "sre/chain/chain_steps.cuh"
#include "sre/cpu/team/vector_team.hpp"

#include "banded/view_fold_checks.hpp"

#include <gtest/gtest.h>

namespace sre
{
    namespace
    {
        template <class Step, class Real, int N, int Rho, int Depth>
        void expectMatchesDense()
        {
            constexpr double kTolerance = std::is_same_v<Real, double> ? 1e-9 : 1e-3;
            test::expectFoldMatchesDense<Step, Real, N, Rho, Depth, 1, kVectorThread>(kTolerance);
        }

        template <class Step>
        void expectEveryShapeMatchesDense()
        {
            expectMatchesDense<Step, double, 1, 1, 8>();
            expectMatchesDense<Step, double, 1, 2, 16>();
            expectMatchesDense<Step, float, 1, 2, 9>();
            expectMatchesDense<Step, double, 2, 3, 7>();
            expectMatchesDense<Step, double, 3, 1, 2>();
            expectMatchesDense<Step, double, 3, 1, 9>();
            expectMatchesDense<Step, double, 3, 2, 2>();
            expectMatchesDense<Step, double, 3, 2, 16>();
            expectMatchesDense<Step, double, 3, 4, 11>();
            expectMatchesDense<Step, double, 5, 6, 16>();
            expectMatchesDense<Step, float, 3, 3, 9>();
            expectMatchesDense<Step, float, 14, 2, 16>();
            expectMatchesDense<Step, float, 9, 3, 8>();
            expectMatchesDense<Step, double, 40, 2, 4>();
        }

        TEST(ViewFold, RiccatiKalmanMatchesDenseViewSolve) { expectEveryShapeMatchesDense<RiccatiKalmanStep>(); }
        TEST(ViewFold, ResolventMatchesDenseViewSolve) { expectEveryShapeMatchesDense<ResolventStep>(); }

        // Starting superblock condensation below the top level must match a standalone dense solve truncated at that
        // certified depth.
        TEST(ViewFold, CertifiedDepthMatchesShallowerView)
        {
            constexpr int N = 3, Rho = 2, Depth = 16;
            const test::BandedView v = test::makeBandedView(N, Rho, 1.0, test::Curvature::Indefinite, 5);
            for (int depth : {2, 5, 11})
                test::expectClosure(
                    test::foldClosure<RiccatiKalmanStep, double, N, Rho, Depth, 1, kVectorThread>(v, depth - 1),
                    test::denseClosure(v, depth), v.tau, 1e-9);
        }
    } // namespace
} // namespace sre
