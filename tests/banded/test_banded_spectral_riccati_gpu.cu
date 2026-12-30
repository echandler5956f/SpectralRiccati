#include "sre/banded/banded_spectral_riccati.cuh"
#include "sre/banded/banded_view_team.cuh"
#include "sre/banded/legendre_operator_table.hpp"
#include "sre/runtime/device_buffer.hpp"
#include "sre/team/team_launch.cuh"

#include "../support/tile_layout.hpp"
#include "banded_view_oracle.hpp"

#include <gtest/gtest.h>

#include <type_traits>

namespace sre
{
    namespace
    {
        using test::Curvature;

        template <class Recursion, int N, int Rho, int Depth, class Real, int W>
        __global__ void __launch_bounds__(Team<W>::BlockLanes)
            condenseKernel(const Real *operators, const Real *modes, Real tau, char *workspace, Real *effective,
                           Real *maps)
        {
            extern __shared__ __align__(16) char scratch[];
            TeamArena<W> arena{workspace};
            typename Recursion::template Work<Real, W> work(arena);
            const LocalModes<const Real, N, Rho, W> local{{modes}};
            const HamiltonianView<N, Real, W> mean{{effective}};
            const TeamTile<Real, 2 * N * Rho, 2 * N, W> forcing_maps{maps};
            Recursion::condense(blockTeam<W>(scratch), LegendreOperators<Real, Rho, Depth>{operators}, local, tau,
                                Recursion::Geometry::Count, work, mean, forcing_maps);
        }

        template <int N, int Rho, int Depth, class Real, int W>
        test::ViewClosure deviceClosure(const test::BandedView &v)
        {
            using Recursion = BandedSpectralRiccati<N, Rho, Depth>;
            const std::vector<Real> modes = test::tileEntries<3 * N * Rho, N, W, Real>(test::modeBlocks(v));
            const std::vector<Real> operators = legendreOperatorTable<Real>({Rho, Depth}, Depth);
            TeamArena<W> measure{nullptr};
            typename Recursion::template Work<Real, W> sizing(measure);
            DeviceBuffer<char> workspace(measure.used);
            DeviceBuffer<Real> device_operators(operators.size());
            DeviceBuffer<Real> device_modes(modes.size()), effective(test::TileEntries<3 * N, N, W, Real>),
                maps(test::TileEntries<2 * N * Rho, 2 * N, W, Real>);
            device_operators.upload(operators);
            device_modes.upload(modes);
            if constexpr (Team<W>::Block)
                launchClusters<W>(condenseKernel<Recursion, N, Rho, Depth, Real, W>, 1, nullptr,
                                  device_operators.data(), device_modes.data(), Real(v.tau), workspace.data(),
                                  effective.data(), maps.data());
            else
                condenseKernel<Recursion, N, Rho, Depth, Real, W>
                    <<<1, W>>>(device_operators.data(), device_modes.data(), Real(v.tau), workspace.data(),
                               effective.data(), maps.data());
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return test::closureOf(
                test::denseEntries<3 * N, N, W>(effective.download()),
                test::transposedEntries(test::denseEntries<2 * N * Rho, 2 * N, W>(maps.download()), 2 * N * Rho), N);
        }

        constexpr double kDoubleTolerance = 1e-12;
        constexpr double kFloatTolerance = 1e-4;

        template <class Real>
        constexpr double toleranceFor = std::is_same_v<Real, double> ? kDoubleTolerance : kFloatTolerance;

        template <int N, int Rho, int Depth, class Real, int W>
        void expectMatchesDense()
        {
            const test::Dense p = test::representativeHessian(N, 3);
            for (Curvature curvature : {Curvature::Definite, Curvature::Indefinite, Curvature::Singular})
                for (double stiffness : {1.0, 10.0})
                {
                    const test::BandedView v = test::makeBandedView(N, Rho, stiffness, curvature, 17 * Rho + Depth);
                    const test::ViewClosure dense = test::denseClosure(v, Depth),
                                            recursion = deviceClosure<N, Rho, Depth, Real, W>(v);
                    EXPECT_LT(test::relativeError(recursion.effective, dense.effective), toleranceFor<Real>)
                        << "n " << N << " rho " << Rho << " W " << W << " stiffness " << stiffness;
                    EXPECT_LT(test::relativeError(recursion.maps, dense.maps), toleranceFor<Real>)
                        << "n " << N << " rho " << Rho << " W " << W << " stiffness " << stiffness;
                    EXPECT_LT(test::relativeError(test::closedAt(recursion, v.tau, p), test::closedAt(dense, v.tau, p)),
                              toleranceFor<Real>)
                        << "n " << N << " rho " << Rho << " W " << W << " stiffness " << stiffness;
                }
        }

        TEST(BandedSpectralRiccatiDevice, MatchesDenseViewSolve)
        {
            expectMatchesDense<14, 6, 32, double, 512>();
            expectMatchesDense<14, 6, 32, float, 512>();
            expectMatchesDense<14, 6, 32, float, 4 * kBlockTeamLanes>();
            expectMatchesDense<4, 3, 32, float, 16>();
            expectMatchesDense<4, 2, 16, double, 8>();
            expectMatchesDense<14, 2, 16, float, 32>();
            expectMatchesDense<14, 2, 2, float, 32>();
        }

        // Multi-warp block dimensions are paired with prime state counts to test non power-of-two dimensions.
        TEST(BandedSpectralRiccatiDevice, LargeStatesMatchDenseViewSolve)
        {
            expectMatchesDense<36, 2, 6, float, BandedViewTeamWidth<36, 2>>();
            expectMatchesDense<37, 2, 4, float, BandedViewTeamWidth<37, 2>>();
            expectMatchesDense<72, 2, 3, float, BandedViewTeamWidth<72, 2>>();
            expectMatchesDense<36, 2, 6, double, BandedViewTeamWidth<36, 2>>();
        }

        // For Rho > 2, multi-mode superblocks exercise intra-superblock integration shifts and forcing permutations.
        TEST(BandedSpectralRiccatiDevice, EveryResolutionMatchesDenseViewSolve)
        {
            expectMatchesDense<13, 2, 7, float, BandedViewTeamWidth<13, 2>>();
            expectMatchesDense<13, 3, 9, float, BandedViewTeamWidth<13, 3>>();
            expectMatchesDense<13, 4, 11, float, BandedViewTeamWidth<13, 4>>();
            expectMatchesDense<13, 5, 12, float, BandedViewTeamWidth<13, 5>>();
            expectMatchesDense<13, 6, 13, float, BandedViewTeamWidth<13, 6>>();
            expectMatchesDense<36, 3, 6, float, BandedViewTeamWidth<36, 3>>();
        }
    } // namespace
} // namespace sre
