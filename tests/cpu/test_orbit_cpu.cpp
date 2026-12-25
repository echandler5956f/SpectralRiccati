#include "sre/chain/chain_steps.cuh"
#include "sre/cpu/sqp/cpu_newton_sqp.hpp"
#include "sre/legendre/host_legendre.hpp"
#include "sre/sqp/sqp_results.hpp"

#include "../../applications/astrodynamics/cold_start.hpp"
#include "sqp/concave_controls.cuh"
#include "sqp/step_probe.cuh"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace sre::cpu
{
    namespace
    {
        using astrodynamics::OrbitTransfer;
        constexpr double kShortHorizon = 100.0, kControlShift = 2.0;
        constexpr int kNoneDiverging = -1, kPrintedProblems = 2;

        struct Outcome
        {
            int iterations, status;
            std::vector<double> objectives, krylov, steps, shifts;

            double objective() const { return objectives.back(); }
        };

        SqpSettings tightSettings()
        {
            SqpSettings settings;
            settings.krylov_tolerance = 1e-10;
            return settings;
        }

        // Perturbing batch members b > 0 by b * kControlShift forces backtracking line-search steps alongside the
        // unshifted reference member.
        template <class Step, class LatticeReal = double, class P = OrbitTransfer>
        std::vector<Outcome> solveBatch(int s, int count, int threads, const SqpSettings &settings = tightSettings(),
                                        int diverging = kNoneDiverging,
                                        const typename P::Data &data = OrbitTransfer::benchmark(kShortHorizon))
        {
            constexpr int Rho = 2, Depth = 8;
            const HostLegendre legendre(s, Rho);
            CpuNewtonSqp<P, Rho, Depth, Step, LatticeReal> sqp(legendre.geometry(), legendre.tables(), count, settings,
                                                               data, threads);
            const NodeGeometry geometry = legendre.geometry();
            const astrodynamics::ColdStart start =
                astrodynamics::coldStart(data, std::vector<double>(geometry.nodes, geometry.nodes + s));
            const auto &a = sqp.get_storage();
            for (int b = 0; b < count; ++b)
            {
                std::copy(start.initial_state.begin(), start.initial_state.end(), a.initial_states.data + 4 * b);
                std::copy(start.rates.begin(), start.rates.end(), a.rates.data + 4L * s * b);
                for (int i = 0; i < s; ++i)
                    a.controls.data[long(b) * s + i] = b == diverging ? NAN : start.controls[i] + b * kControlShift;
                a.horizons[b] = data.horizon;
            }
            sqp.run();
            const SqpResults &results = sqp.get_results();
            std::vector<Outcome> outcomes;
            for (int b = 0; b < count; ++b)
            {
                Outcome out{results.iterations[b], results.statuses[b], {}, {}, {}, {}};
                const double *row = results.history + long(b) * historyRows(settings.max_iterations) * HistoryWidth;
                for (int it = 0; it <= out.iterations; ++it, row += HistoryWidth)
                {
                    if (b < kPrintedProblems)
                        std::printf("s %4d  problem %d  it %2d  J %.12e  C %.2e  G %.2e  krylov %2.0f  alpha %.3f\n", s,
                                    b, it, row[kHistoryObjective], row[kHistoryDefect], row[kHistoryStationarity],
                                    row[kHistoryKrylov], row[kHistoryStep]);
                    out.objectives.push_back(row[kHistoryObjective]);
                    out.krylov.push_back(row[kHistoryKrylov]);
                    if (it == out.iterations) break;
                    out.steps.push_back(row[kHistoryStep]);
                    out.shifts.push_back(row[kHistoryShift]);
                }
                outcomes.push_back(out);
            }
            return outcomes;
        }

        void expectSameSolve(const Outcome &got, const Outcome &expected)
        {
            EXPECT_EQ(got.status, expected.status);
            EXPECT_EQ(got.iterations, expected.iterations);
            EXPECT_EQ(got.objectives, expected.objectives);
        }

        TEST(CpuOrbitSqp, ConvergesAndIsMeshIndependent)
        {
            const Outcome coarse = solveBatch<RiccatiKalmanStep>(256, 1, 1)[0];
            const Outcome fine = solveBatch<ResolventStep>(512, 1, 4)[0];
            EXPECT_EQ(coarse.status, kSqpConverged);
            EXPECT_EQ(fine.status, kSqpConverged);
            EXPECT_NEAR(coarse.objective(), fine.objective(), 1e-9 * std::fabs(fine.objective()));
        }

        TEST(CpuOrbitSqp, FloatLatticeReachesTheDoubleOptimum)
        {
            const Outcome reference = solveBatch<RiccatiKalmanStep>(256, 1, 1)[0];
            const Outcome single = solveBatch<RiccatiKalmanStep, float>(256, 1, 1)[0];
            EXPECT_EQ(single.status, kSqpConverged);
            EXPECT_EQ(single.iterations, reference.iterations);
            EXPECT_NEAR(single.objective(), reference.objective(), 1e-11 * std::fabs(reference.objective()));
        }

        TEST(CpuOrbitSqp, ThreadsAndBatchesKeepEveryDigit)
        {
            const std::vector<Outcome> serial = solveBatch<RiccatiKalmanStep>(256, 3, 1);
            expectSameSolve(solveBatch<RiccatiKalmanStep>(256, 1, 4)[0], serial[0]);
            const std::vector<Outcome> parallel = solveBatch<RiccatiKalmanStep>(256, 3, 4);
            for (int b = 0; b < 3; ++b) expectSameSolve(parallel[b], serial[b]);
            EXPECT_LT(*std::min_element(serial[1].steps.begin(), serial[1].steps.end()), 1.0);
            EXPECT_NEAR(serial[1].objective(), serial[0].objective(), 1e-6 * std::fabs(serial[0].objective()));
        }

        TEST(CpuOrbitSqp, DivergedProblemsLeaveTheBatch)
        {
            const std::vector<Outcome> clean = solveBatch<RiccatiKalmanStep>(256, 2, 2);
            const std::vector<Outcome> batch = solveBatch<RiccatiKalmanStep>(256, 3, 2, tightSettings(), 2);
            EXPECT_EQ(batch[2].status, kSqpDiverged);
            EXPECT_EQ(batch[2].iterations, 0);
            for (int b = 0; b < 2; ++b) expectSameSolve(batch[b], clean[b]);
        }

        TEST(CpuOrbitSqp, UncorrectedInertiaStopsTheProblem)
        {
            using Concave = test::ConcaveControls<OrbitTransfer>;
            const OrbitTransfer::Data transfer = OrbitTransfer::benchmark(kShortHorizon);
            const Concave::Data concave{{transfer}, 1};
            SqpSettings settings = tightSettings();
            settings.max_iterations = 2;
            const auto solve = [&]
            { return solveBatch<RiccatiKalmanStep, double, Concave>(256, 2, 2, settings, kNoneDiverging, concave); };
            const std::vector<Outcome> corrected = solve();
            settings.max_shift_rounds = 1;
            const std::vector<Outcome> stopped = solve();
            EXPECT_EQ(corrected[1].status, kSqpCapped);
            ASSERT_EQ(corrected[1].iterations, settings.max_iterations);
            EXPECT_GT(corrected[1].shifts[0], 0.0);
            EXPECT_EQ(stopped[1].status, kSqpDiverged);
            EXPECT_EQ(stopped[1].iterations, 0);
            expectSameSolve(stopped[0], corrected[0]);
        }
    } // namespace
} // namespace sre::cpu
