#include "sre/chain/chain_steps.cuh"
#include "sre/collocation/collocation_operator.cuh"
#include "sre/krylov/fgmres.cuh"
#include "sre/krylov/fgmres_storage.cuh"
#include "sre/lattice/lattice_phases.cuh"
#include "sre/lattice/spectral_riccati_lattice.cuh"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/mapping/grid_mapping.cuh"
#include "sre/mapping/team_workspace.hpp"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/captured_graph.hpp"

#include "../support/ltv_problem.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr int kStages = 32, kCycleLength = 20, kMaxIterations = 60;

        template <int N, int Rho, class Real, class K>
        struct Operators
        {
            LatticePhases<N, Rho, 4, ResolventStep, Real, K> lattice;
            CollocationOperator<N, K> collocation;

            SRE_HD Operators from(long b) const { return {lattice.from(b), collocation.from(b)}; }
            SRE_MAPPED
            template <class Map>
            SRE_HD void precondition(Map &map, const K *v, K *z) const
            {
                lattice.apply(map, v, z);
            }
            SRE_MAPPED
            template <class Map>
            SRE_HD void apply(Map &map, const K *z, K *w) const
            {
                collocation.apply(map, z, w);
            }
        };

        template <class Solve>
        struct FactorAndSolve
        {
            Solve solve;

            SRE_HD FactorAndSolve from(long b) const { return {solve.from(b)}; }
            SRE_MAPPED
            template <class Map>
            SRE_HD void operator()(Map &map) const
            {
                solve.operators.lattice.factor(map);
                solve(map);
            }
        };

        enum class Mapped
        {
            Phases,
            Teams
        };

        struct Solution
        {
            std::vector<double> x;
            std::vector<int> iterations, converged;
            std::vector<double> residuals;
            long ranks;
        };

        template <class T>
        std::vector<T> as(const std::vector<double> &values)
        {
            return std::vector<T>(values.begin(), values.end());
        }

        template <int N, int Rho, class Real, class K, class TransformReal>
        struct Case
        {
        };

        template <int N, int Rho, class Real, class K, class TransformReal>
        Solution solve(Case<N, Rho, Real, K, TransformReal>, int batch, double tolerance, Mapped mapped,
                       int cycle_length, int masked)
        {
            constexpr int Pair = 2 * N;
            const GaussLegendreRule rule(kStages);
            const auto transform = makeLegendreTransform<TransformReal>(rule, Rho);
            const auto reference_transform = makeLegendreTransform<double>(rule, Rho);
            const NodeGeometry geometry{kStages, rule.get_nodes(), rule.get_complements(), rule.get_weights(),
                                        rule.get_view_widths()};
            const std::vector<double> nodes = download(rule.get_nodes(), kStages);
            std::vector<test::LtvProblem<N>> problems;
            for (int b = 0; b < batch; ++b) problems.emplace_back(b + 1, 3.0, 0.6);
            const test::BatchData<N> data(problems, std::vector<long double>(nodes.begin(), nodes.end()));
            DeviceBuffer<double> exact_hamiltonians(data.hamiltonians.size()), forcing(data.forcing.size()),
                horizons(data.horizons.size()), terminal(data.terminal_hessians.size()), anchors(data.anchors.size());
            DeviceBuffer<K> hamiltonians(data.hamiltonians.size());
            exact_hamiltonians.upload(data.hamiltonians);
            hamiltonians.upload(as<K>(data.hamiltonians));
            forcing.upload(data.forcing);
            horizons.upload(data.horizons);
            terminal.upload(data.terminal_hessians);
            anchors.upload(data.anchors);
            std::vector<int> keep(batch, 1);
            if (masked >= 0) keep[masked] = 0;
            DeviceBuffer<int> flags(batch);
            flags.upload(keep);

            const long length = long(Pair) * kStages, count = batch * length;
            const BatchStorage<CollocationScratch<N, K>> scratch(CollocationScratch<N, K>{kStages}, batch);
            const CollocationOperator<N, K> collocation{kStages, hamiltonians.data(), horizons.data(), terminal.data(),
                                                        scratch.get_arrays()};
            const SpectralRiccatiLattice<N, Rho, 4, ResolventStep, Real, K> lattices(geometry, batch);
            const auto lattice = lattices.phases(hamiltonians.data(), horizons.data(), terminal.data(), false);
            DeviceBuffer<K> rhs(count), solution(count);
            SRE_CUDA(cudaMemset(solution.data(), 0, count * sizeof(K)));
            GridMapping map(batch, *transform);
            map.on(nullptr, {}, [&] { collocation.rightHandSide(map, forcing.data(), anchors.data(), rhs.data()); });
            SRE_CUDA(cudaDeviceSynchronize());
            const FgmresStorage<K> storage(batch, length, cycle_length);
            const FactorAndSolve<FgmresSolve<K, Operators<N, Rho, Real, K>>> program{
                {storage.solver(kMaxIterations, tolerance), {lattice, collocation}, rhs.data(), solution.data()}};
            TeamWorkspace measure{TeamLanesOf<decltype(program)>, transform->get_dense_tables()};
            program(measure);
            cudaStream_t stream;
            SRE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            const CapturedGraph graph(stream,
                                      [&](cudaStream_t cs)
                                      {
                                          map.on(cs, {flags.data()},
                                                 [&]
                                                 {
                                                     if (mapped == Mapped::Teams) map.fuse(program);
                                                     else program(map);
                                                 });
                                      });
            graph.launch(stream);
            SRE_CUDA(cudaStreamSynchronize(stream));
            SRE_CUDA(cudaStreamDestroy(stream));

            const std::vector<K> found = solution.download();
            const std::vector<double> x(found.begin(), found.end());
            const BatchStorage<CollocationScratch<N>> exact_scratch(CollocationScratch<N>{kStages}, batch);
            const CollocationOperator<N> exact{kStages, exact_hamiltonians.data(), horizons.data(), terminal.data(),
                                               exact_scratch.get_arrays()};
            DeviceBuffer<double> exact_rhs(count), exact_x(count), image(count);
            exact_x.upload(x);
            GridMapping exact_map(batch, *reference_transform);
            exact_map.on(nullptr, {},
                         [&]
                         {
                             exact.rightHandSide(exact_map, forcing.data(), anchors.data(), exact_rhs.data());
                             exact.apply(exact_map, exact_x.data(), image.data());
                         });
            SRE_CUDA(cudaDeviceSynchronize());
            const std::vector<double> r = exact_rhs.download(), cx = image.download();
            std::vector<double> residuals(batch);
            for (int b = 0; b < batch; ++b)
            {
                double difference = 0, norm = 0;
                for (long e = b * length; e < (b + 1) * length; ++e)
                {
                    difference += (r[e] - cx[e]) * (r[e] - cx[e]);
                    norm += r[e] * r[e];
                }
                residuals[b] = std::sqrt(difference / norm);
            }
            return {x, download(storage.get_arrays().iterations, batch),
                    download(storage.get_arrays().converged, batch), residuals, measure.ranks};
        }

        constexpr double kResidualMargin = 2.0;

        template <int N, int Rho, class Real, class K, class TransformReal>
        Solution expectAgreement(Case<N, Rho, Real, K, TransformReal> solved, int batch, double tolerance,
                                 double agreement, bool same_steps, int cycle_length = kCycleLength, int masked = -1)
        {
            const long length = long(2 * N) * kStages;
            const Solution phases = solve(solved, batch, tolerance, Mapped::Phases, cycle_length, masked);
            const Solution teams = solve(solved, batch, tolerance, Mapped::Teams, cycle_length, masked);
            for (int b = 0; b < batch; ++b)
            {
                EXPECT_EQ(teams.converged[b], b != masked);
                if (same_steps) EXPECT_EQ(teams.iterations[b], phases.iterations[b]);
                double difference = 0, norm = 0;
                for (long e = b * length; e < (b + 1) * length; ++e)
                {
                    difference += (teams.x[e] - phases.x[e]) * (teams.x[e] - phases.x[e]);
                    norm += phases.x[e] * phases.x[e];
                }
                if (b == masked)
                {
                    EXPECT_EQ(norm, 0.0);
                    continue;
                }
                EXPECT_LT(std::sqrt(difference / norm), agreement);
                EXPECT_LT(teams.residuals[b], kResidualMargin * tolerance);
                EXPECT_LT(phases.residuals[b], kResidualMargin * tolerance);
            }
            return teams;
        }
    } // namespace

    TEST(TeamMapping, FusedSolveMatchesItsPhaseLaunches)
    {
        expectAgreement(Case<4, 2, double, double, double>{}, 3, 1e-12, 1e-9, true, kCycleLength, 1);
    }
    TEST(TeamMapping, FusedSolveMatchesItsPhaseLaunchesOnFloatTransforms)
    {
        expectAgreement(Case<4, 2, double, double, float>{}, 3, 1e-5, 1e-3, true, kCycleLength, 1);
    }

    // At N = 6 in FP32, parallel 16-lane view sub-teams exceed one block and promote each problem team to a
    // multi-block cluster.
    TEST(TeamMapping, ClusterTeamsFactorAndSolveAsTheGridsLaunches)
    {
        if (!deviceHasClusters()) GTEST_SKIP() << "this GPU has no thread-block clusters";
        const Solution teams = expectAgreement(Case<6, 2, float, double, double>{}, 2, 1e-10, 1e-7, true);
        EXPECT_GE(teams.ranks, 2);
    }

    TEST(TeamMapping, FloatFieldsMeetTheResidualTheyReport)
    {
        constexpr int kOnePosition = 1;
        expectAgreement(Case<4, 2, double, float, float>{}, 3, 1e-5, 1e-3, false);
        expectAgreement(Case<4, 2, double, float, float>{}, 3, 1e-6, 1e-3, false);
        const Solution restarted =
            expectAgreement(Case<4, 1, double, float, float>{}, 3, 1e-6, 1e-3, false, kOnePosition);
        EXPECT_GT(*std::max_element(restarted.iterations.begin(), restarted.iterations.end()), kOnePosition);
        const FgmresStorage<float> storage(1, 2 * 4 * kStages, kCycleLength);
        EXPECT_THROW(storage.solver(kMaxIterations, 1e-8), std::invalid_argument);
    }
} // namespace sre
