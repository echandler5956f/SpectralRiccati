#include "sre/banded/banded_view_chain.cuh"
#include "sre/banded/banded_view_team.cuh"
#include "sre/banded/legendre_operator_table.hpp"
#include "sre/chain/chain_steps.cuh"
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

        template <class Chain, int N, int Rho, int Depth, class Real, int W>
        __global__ void __launch_bounds__(Team<W>::BlockLanes)
            condenseKernel(const Real *coefficients, const Real *modes, Real tau, char *workspace, Real *effective,
                           Real *maps)
        {
            extern __shared__ __align__(16) char scratch[];
            TeamArena<W> arena{workspace};
            typename Chain::template Work<Real, W> work(arena);
            const LocalModes<const Real, N, Rho, W> local{{modes}};
            const HamiltonianView<N, Real, W> mean{{effective}};
            const TeamTile<Real, 2 * N, 2 * N * Rho, W> forcing_maps{maps};
            Chain::condense(blockTeam<W>(scratch), LegendreOperators<Real, Rho, Depth>{coefficients}, local, tau,
                            Chain::Geometry::Count, work, mean, forcing_maps);
        }

        template <class Step, int N, int Rho, int Depth, class Real, int W>
        test::ViewClosure deviceClosure(const test::BandedView &v)
        {
            using Chain = BandedViewChain<Step, N, Rho, Depth, SuperblockPadding<W>>;
            const std::vector<Real> modes = test::tileEntries<3 * N * Rho, N, W, Real>(test::modeBlocks(v));
            const std::vector<Real> coefficients = legendreOperatorTable<Real>({Rho, Depth}, Depth);
            TeamArena<W> measure{nullptr};
            typename Chain::template Work<Real, W> sizing(measure);
            DeviceBuffer<char> workspace(measure.used);
            DeviceBuffer<Real> device_coefficients(coefficients.size());
            DeviceBuffer<Real> device_modes(modes.size()), effective(test::TileEntries<3 * N, N, W, Real>),
                maps(test::TileEntries<2 * N, 2 * N * Rho, W, Real>);
            device_coefficients.upload(coefficients);
            device_modes.upload(modes);
            if constexpr (Team<W>::Block)
                launchClusters<W>(condenseKernel<Chain, N, Rho, Depth, Real, W>, 1, nullptr, device_coefficients.data(),
                                  device_modes.data(), Real(v.tau), workspace.data(), effective.data(), maps.data());
            else
                condenseKernel<Chain, N, Rho, Depth, Real, W><<<1, W>>>(device_coefficients.data(), device_modes.data(),
                                                                        Real(v.tau), workspace.data(), effective.data(),
                                                                        maps.data());
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return test::closureOf(test::denseEntries<3 * N, N, W>(effective.download()),
                                   test::denseEntries<2 * N, 2 * N * Rho, W>(maps.download()), N);
        }

        constexpr double kDoubleTolerance = 1e-12;
        constexpr double kFloatTolerance = 1e-4;

        template <class Real>
        constexpr double toleranceFor = std::is_same_v<Real, double> ? kDoubleTolerance : kFloatTolerance;

        template <class Step, int N, int Rho, int Depth, class Real, int W>
        void expectMatchesDense()
        {
            const test::Dense p = test::representativeHessian(N, 3);
            for (Curvature curvature : {Curvature::Definite, Curvature::Indefinite, Curvature::Singular})
                for (double stiffness : {1.0, 10.0})
                {
                    const test::BandedView v = test::makeBandedView(N, Rho, stiffness, curvature, 17 * Rho + Depth);
                    const test::ViewClosure dense = test::denseClosure(v, Depth),
                                            chain = deviceClosure<Step, N, Rho, Depth, Real, W>(v);
                    EXPECT_LT(test::relativeError(chain.effective, dense.effective), toleranceFor<Real>)
                        << "n " << N << " rho " << Rho << " W " << W << " stiffness " << stiffness;
                    EXPECT_LT(test::relativeError(chain.maps, dense.maps), toleranceFor<Real>)
                        << "n " << N << " rho " << Rho << " W " << W << " stiffness " << stiffness;
                    EXPECT_LT(test::relativeError(test::closedAt(chain, v.tau, p), test::closedAt(dense, v.tau, p)),
                              toleranceFor<Real>)
                        << "n " << N << " rho " << Rho << " W " << W << " stiffness " << stiffness;
                }
        }

        TEST(BandedViewChainDevice, ResolventMatchesDenseViewSolve)
        {
            expectMatchesDense<ResolventStep, 14, 6, 32, double, 512>();
            expectMatchesDense<ResolventStep, 14, 6, 32, float, 512>();
            expectMatchesDense<ResolventStep, 14, 6, 32, float, 4 * kBlockTeamLanes>();
            expectMatchesDense<ResolventStep, 4, 3, 32, float, 16>();
            expectMatchesDense<ResolventStep, 4, 2, 16, double, 8>();
            expectMatchesDense<ResolventStep, 14, 2, 16, float, 32>();
            expectMatchesDense<ResolventStep, 14, 2, 2, float, 32>();
        }

        // Multi-warp block dimensions are paired with prime state counts to test non power-of-two dimensions.
        TEST(BandedViewChainDevice, LargeStatesMatchDenseViewSolve)
        {
            expectMatchesDense<ResolventStep, 36, 2, 6, float, BandedViewTeamWidth<36, 2>>();
            expectMatchesDense<ResolventStep, 37, 2, 4, float, BandedViewTeamWidth<37, 2>>();
            expectMatchesDense<ResolventStep, 72, 2, 3, float, BandedViewTeamWidth<72, 2>>();
            expectMatchesDense<RiccatiKalmanStep, 36, 2, 6, float, BandedViewTeamWidth<36, 2>>();
        }

        TEST(BandedViewChainDevice, RiccatiKalmanMatchesDenseViewSolve)
        {
            expectMatchesDense<RiccatiKalmanStep, 14, 6, 32, float, 512>();
            expectMatchesDense<RiccatiKalmanStep, 14, 6, 32, float, 4 * kBlockTeamLanes>();
            expectMatchesDense<RiccatiKalmanStep, 4, 3, 32, float, 16>();
            expectMatchesDense<RiccatiKalmanStep, 14, 2, 16, float, 32>();
            expectMatchesDense<RiccatiKalmanStep, 14, 2, 2, float, 32>();
        }
    } // namespace
} // namespace sre
