#include "sre/banded/banded_view_chain.cuh"
#include "sre/banded/banded_view_team.cuh"
#include "sre/banded/depth_bound_table.hpp"
#include "sre/banded/depth_certificate.cuh"
#include "sre/banded/legendre_operator_table.hpp"
#include "sre/chain/chain_steps.cuh"
#include "sre/runtime/device_buffer.hpp"
#include "sre/team/team_launch.cuh"

#include "../support/tile_layout.hpp"
#include "banded_view_oracle.hpp"

#include <gtest/gtest.h>

namespace sre
{
    namespace
    {
        using test::Curvature;
        constexpr int N = 14, Rho = 6, Depth = 64, W = kBlockTeamLanes;
        using Certificate = DepthCertificate<N, Rho, Depth>;
        using Candidates = Certificate::Candidates;
        constexpr double kFloatTolerance = 1e-4;
        // Certifying backward truncation error below 1 FP32 ULP keeps forward agreement with the full chain within 4
        // FP32 ULPs.
        constexpr double kTruncationTolerance = 4 * 0x1p-24;

        __global__ void certifyKernel(DepthBoundTables<Rho, Depth> tables, const float *modes, float tau,
                                      int *candidate)
        {
            extern __shared__ __align__(16) char arena_bytes[];
            TeamArena<kWarpLanes> arena{arena_bytes};
            Certificate::Work<kWarpLanes> work(arena);
            const LocalModes<const float, N, Rho, kWarpLanes> local{{modes}};
            const int c = Certificate::candidate(Team<kWarpLanes>{int(threadIdx.x)}, tables, local, tau, work);
            if (threadIdx.x == 0) *candidate = c;
        }

        template <class Chain>
        __global__ void __launch_bounds__(W) condenseKernel(const float *coefficients, const float *modes, float tau,
                                                            int top, char *workspace, float *effective, float *maps)
        {
            extern __shared__ __align__(16) char scratch[];
            TeamArena<W> arena{workspace};
            typename Chain::template Work<float, W> work(arena);
            Chain::condense(Team<W>{int(threadIdx.x), 0xffffffffu, scratch},
                            LegendreOperators<float, Rho, Depth>{coefficients},
                            LocalModes<const float, N, Rho, W>{{modes}}, tau, top, work,
                            HamiltonianView<N, float, W>{{effective}}, TeamTile<float, 2 * N, 2 * N * Rho, W>{maps});
        }

        int certify(const std::vector<float> &modes, float tau)
        {
            const std::vector<float> table = depthBoundTable({{Rho, Depth}});
            DeviceBuffer<float> device_table(table.size()), device_modes(modes.size());
            DeviceBuffer<int> candidate(1);
            device_table.upload(table);
            device_modes.upload(modes);
            TeamArena<kWarpLanes> measure{nullptr};
            Certificate::Work<kWarpLanes> sizing(measure);
            cudaFuncSetAttribute(certifyKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(measure.used));
            certifyKernel<<<1, kWarpLanes, measure.used>>>({device_table.data()}, device_modes.data(), tau,
                                                           candidate.data());
            return candidate.download()[0];
        }

        template <class Step>
        test::ViewClosure chainFrom(const std::vector<float> &modes, float tau, int c)
        {
            using Chain = BandedViewChain<Step, N, Rho, Depth, SuperblockPadding<W>>;
            const std::vector<float> coefficients = legendreOperatorTable<float>({Rho, Depth}, Candidates::depth(c));
            TeamArena<W> measure{nullptr};
            typename Chain::template Work<float, W> sizing(measure);
            DeviceBuffer<char> workspace(measure.used);
            const std::vector<float> tiles =
                test::tileEntries<3 * N * Rho, N, W, float>(std::vector<double>(modes.begin(), modes.end()));
            DeviceBuffer<float> device_coefficients(coefficients.size()), device_modes(tiles.size());
            DeviceBuffer<float> effective(test::TileEntries<3 * N, N, W, float>),
                maps(test::TileEntries<2 * N, 2 * N * Rho, W, float>);
            device_coefficients.upload(coefficients);
            device_modes.upload(tiles);
            condenseKernel<Chain><<<1, W, kBlockTeamScratch>>>(device_coefficients.data(), device_modes.data(), tau,
                                                               Candidates::top(c), workspace.data(), effective.data(),
                                                               maps.data());
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return test::closureOf(test::denseEntries<3 * N, N, W>(effective.download()),
                                   test::denseEntries<2 * N, 2 * N * Rho, W>(maps.download()), N);
        }

        template <class Step>
        void expectTruncationExact()
        {
            const test::Dense p = test::representativeHessian(N, 3);
            int truncated = 0, deeper = 0;
            for (double stiffness : {1.0, 3.0, 6.0})
                for (Curvature curvature : {Curvature::Definite, Curvature::Indefinite, Curvature::Singular})
                {
                    const test::BandedView v = test::makeBandedView(N, Rho, stiffness, curvature, 29);
                    const std::vector<double> blocks = test::modeBlocks(v);
                    const std::vector<float> modes(blocks.begin(), blocks.end());
                    const int c = certify(modes, float(v.tau));
                    truncated += c < Candidates::Bounded;
                    deeper += c > 0 && c < Candidates::Bounded;
                    const test::ViewClosure dense = test::denseClosure(v, Depth),
                                            whole = chainFrom<Step>(modes, float(v.tau), Candidates::Bounded),
                                            part = chainFrom<Step>(modes, float(v.tau), c);
                    EXPECT_LT(test::relativeError(part.effective, whole.effective), kTruncationTolerance) << "c " << c;
                    EXPECT_LT(test::relativeError(part.maps, whole.maps), kTruncationTolerance) << "c " << c;
                    for (const test::ViewClosure *reference : {&whole, &dense})
                    {
                        EXPECT_LT(test::relativeError(part.effective, reference->effective), kFloatTolerance)
                            << "c " << c;
                        EXPECT_LT(test::relativeError(part.maps, reference->maps), kFloatTolerance) << "c " << c;
                        EXPECT_LT(
                            test::relativeError(test::closedAt(part, v.tau, p), test::closedAt(*reference, v.tau, p)),
                            kFloatTolerance)
                            << "c " << c;
                    }
                }
            EXPECT_GT(truncated, 0);
            EXPECT_GT(deeper, 0);
        }

        TEST(CertifiedDepth, ResolventTruncationIsExact) { expectTruncationExact<ResolventStep>(); }
        TEST(CertifiedDepth, RiccatiKalmanTruncationIsExact) { expectTruncationExact<RiccatiKalmanStep>(); }

        TEST(CertifiedDepth, StiffViewKeepsTheWholeDepth)
        {
            const test::BandedView v = test::makeBandedView(N, Rho, 10.0, Curvature::Indefinite, 29);
            const std::vector<double> blocks = test::modeBlocks(v);
            EXPECT_EQ(certify(std::vector<float>(blocks.begin(), blocks.end()), float(v.tau)), Candidates::Bounded);
        }
    } // namespace
} // namespace sre
