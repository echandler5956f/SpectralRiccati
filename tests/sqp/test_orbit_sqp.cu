#include "sre/chain/chain_steps.cuh"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/device_buffer.hpp"
#include "sre/sqp/newton_sqp.cuh"

#include "../../applications/astrodynamics/cold_start.hpp"
#include "concave_controls.cuh"
#include "step_probe.cuh"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace sre
{
    namespace
    {
        using astrodynamics::OrbitTransfer;
        constexpr double kShortHorizon = 100.0;

        struct Outcome
        {
            double objective;
            int iterations;
            int status;
            std::vector<double> objectives;
            std::vector<double> steps;
            std::vector<double> shifts;
        };

        SqpSettings tightSettings()
        {
            SqpSettings settings;
            settings.krylov_tolerance = 1e-10;
            return settings;
        }

        constexpr double kControlShift = 2.0;
        constexpr int kNoneDiverging = -1;
        constexpr int kPrintedProblems = 4;

        template <int Depth, class TransformReal = double, class P = OrbitTransfer>
        std::vector<Outcome> solveBatch(int s, int count, const SqpSettings &settings = tightSettings(),
                                        int diverging = kNoneDiverging,
                                        const typename P::Data &data = OrbitTransfer::benchmark(kShortHorizon))
        {
            const GaussLegendreRule rule(s);
            const auto transform = makeLegendreTransform<TransformReal>(rule, 2);
            const NodeGeometry geometry{s, rule.get_nodes(), rule.get_complements(), rule.get_weights(),
                                        rule.get_view_widths()};
            NewtonSqp<P, 2, Depth, ResolventStep> sqp(geometry, *transform, count, settings, data);

            std::vector<double> nodes(s);
            SRE_CUDA(cudaMemcpy(nodes.data(), rule.get_nodes(), s * sizeof(double), cudaMemcpyDeviceToHost));
            const astrodynamics::ColdStart start = astrodynamics::coldStart(data, nodes);
            std::vector<double> initial_states, rates, controls, horizons;
            for (int b = 0; b < count; ++b)
            {
                initial_states.insert(initial_states.end(), start.initial_state.begin(), start.initial_state.end());
                rates.insert(rates.end(), start.rates.begin(), start.rates.end());
                for (double u : start.controls) controls.push_back(b == diverging ? NAN : u + b * kControlShift);
                horizons.push_back(data.horizon);
            }
            const SqpArrays<4, 1, double> &st = sqp.get_storage();
            upload(st.initial_states.data, initial_states);
            upload(st.rates.data, rates);
            upload(st.controls.data, controls);
            upload(st.horizons, horizons);

            cudaStream_t stream;
            SRE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            sqp.run(stream);
            SRE_CUDA(cudaStreamSynchronize(stream));
            SRE_CUDA(cudaStreamDestroy(stream));
            const std::vector<int> iterations = sqp.downloadIterations();
            const std::vector<double> history = sqp.downloadHistory();
            const SqpResults &results = sqp.get_results();
            const std::vector<double> objectives = download(results.objectives, count),
                                      merits = download(results.merits, count),
                                      defects = download(results.defects, count),
                                      stationarities = download(results.stationarities, count);
            const std::vector<int> statuses = download(results.statuses, count);
            std::vector<Outcome> outcomes;
            for (int b = 0; b < count; ++b)
            {
                const auto row = [&](int it)
                {
                    return history.data() + (std::size_t(b) * historyRows(settings.max_iterations) + it) * HistoryWidth;
                };
                // When evaluate_last_iterate is false, an iteration-capped solve leaves its final evaluated metrics in
                // the preceding history row.
                const int last_row = iterations[b] - (!settings.evaluate_last_iterate && statuses[b] == kSqpCapped);
                for (int it = 0; it <= last_row && b < kPrintedProblems; ++it)
                    std::printf("s %4d  problem %d  it %2d  J %.12e  C %.2e  G %.2e  krylov %2.0f  alpha %.3f\n", s, b,
                                it, row(it)[kHistoryObjective], row(it)[kHistoryDefect], row(it)[kHistoryStationarity],
                                row(it)[kHistoryKrylov], row(it)[kHistoryStep]);
                const double *last = row(last_row);
                EXPECT_EQ(statuses[b], int(last[kHistoryStatus]));
                if (statuses[b] != kSqpDiverged)
                {
                    EXPECT_EQ(objectives[b], last[kHistoryObjective]);
                    EXPECT_EQ(merits[b], last[kHistoryMerit]);
                    EXPECT_EQ(defects[b], last[kHistoryDefect]);
                    EXPECT_EQ(stationarities[b], last[kHistoryStationarity]);
                }
                std::vector<double> trajectory, steps, shifts;
                for (int it = 0; it <= last_row; ++it) trajectory.push_back(row(it)[kHistoryObjective]);
                for (int it = 0; it < iterations[b]; ++it) steps.push_back(row(it)[kHistoryStep]);
                for (int it = 0; it < iterations[b]; ++it) shifts.push_back(row(it)[kHistoryShift]);
                outcomes.push_back({last[kHistoryObjective], iterations[b], statuses[b], trajectory, steps, shifts});
            }
            return outcomes;
        }
    } // namespace

    TEST(OrbitSqp, ConvergesAndIsMeshIndependent)
    {
        const Outcome coarse = solveBatch<4>(256, 1)[0];
        const Outcome fine = solveBatch<4>(512, 1)[0];
        EXPECT_EQ(coarse.status, kSqpConverged);
        EXPECT_EQ(fine.status, kSqpConverged);
        EXPECT_NEAR(coarse.objective, fine.objective, 1e-9 * std::fabs(fine.objective));
    }

    TEST(OrbitSqp, BatchedProblemsSolveIndependently)
    {
        constexpr double kSoloAgreement = 1e-14;
        const double kOptimumAgreement = SqpSettings{}.defect_tolerance;
        const Outcome solo = solveBatch<4>(256, 1)[0];
        const std::vector<Outcome> batch = solveBatch<4>(256, 2);
        EXPECT_EQ(batch[0].status, kSqpConverged);
        EXPECT_EQ(batch[1].status, kSqpConverged);
        EXPECT_LT(*std::min_element(batch[1].steps.begin(), batch[1].steps.end()), 1.0);
        EXPECT_GT(batch[1].iterations, batch[0].iterations);
        EXPECT_NEAR(batch[0].objective, solo.objective, kSoloAgreement * std::fabs(solo.objective));
        EXPECT_NEAR(batch[1].objective, solo.objective, kOptimumAgreement * std::fabs(solo.objective));
    }

    TEST(OrbitSqp, DivergedProblemsLeaveTheBatch)
    {
        const std::vector<Outcome> clean = solveBatch<4>(256, 2);
        const std::vector<Outcome> batch = solveBatch<4>(256, 3, tightSettings(), 2);
        EXPECT_EQ(batch[2].status, kSqpDiverged);
        EXPECT_EQ(batch[2].iterations, 0);
        for (int b = 0; b < 2; ++b)
        {
            EXPECT_EQ(batch[b].status, kSqpConverged);
            EXPECT_EQ(batch[b].iterations, clean[b].iterations);
            EXPECT_EQ(batch[b].objective, clean[b].objective);
        }
    }

    TEST(OrbitSqp, UncorrectedInertiaStopsTheProblem)
    {
        using Concave = test::ConcaveControls<OrbitTransfer>;
        constexpr int kStages = 256, kCopies = 2, kConcaveCopy = 1, kNoneConcave = -1;
        const OrbitTransfer::Data transfer = OrbitTransfer::benchmark(kShortHorizon);
        const Concave::Data convex{{transfer}, kNoneConcave}, concave{{transfer}, kConcaveCopy};
        SqpSettings settings = tightSettings();
        settings.max_iterations = 2;
        const auto solve = [&](const Concave::Data &data)
        { return solveBatch<4, double, Concave>(kStages, kCopies, settings, kNoneDiverging, data); };
        const std::vector<Outcome> clean = solve(convex), corrected = solve(concave);
        settings.max_shift_rounds = 1;
        const std::vector<Outcome> stopped = solve(concave);
        EXPECT_EQ(corrected[kConcaveCopy].status, kSqpCapped);
        ASSERT_EQ(corrected[kConcaveCopy].iterations, settings.max_iterations);
        EXPECT_GT(corrected[kConcaveCopy].shifts[0], 0.0);
        EXPECT_EQ(stopped[kConcaveCopy].status, kSqpDiverged);
        EXPECT_EQ(stopped[kConcaveCopy].iterations, 0);
        EXPECT_EQ(stopped[kConcaveCopy].objective, clean[kConcaveCopy].objectives[0]);
        for (const std::vector<Outcome> &batch : {corrected, stopped})
        {
            EXPECT_EQ(batch[0].status, clean[0].status);
            EXPECT_EQ(batch[0].iterations, clean[0].iterations);
            EXPECT_EQ(batch[0].objective, clean[0].objective);
        }
    }

    TEST(OrbitSqp, LastIterateEvaluationIsOptional)
    {
        SqpSettings settings = tightSettings();
        settings.max_iterations = 2;
        const Outcome evaluated = solveBatch<4>(256, 1, settings)[0];
        settings.evaluate_last_iterate = false;
        const Outcome unevaluated = solveBatch<4>(256, 1, settings)[0];
        EXPECT_EQ(evaluated.status, kSqpCapped);
        EXPECT_EQ(unevaluated.status, kSqpCapped);
        EXPECT_EQ(unevaluated.iterations, evaluated.iterations);
        ASSERT_EQ(unevaluated.objectives.size(), evaluated.objectives.size() - 1);
        for (std::size_t it = 0; it < unevaluated.objectives.size(); ++it)
            EXPECT_EQ(unevaluated.objectives[it], evaluated.objectives[it]);
        EXPECT_EQ(unevaluated.objective, evaluated.objectives[1]);
    }

    TEST(OrbitSqp, ModelsSeeTheStepOfTheirIterate)
    {
        using Probe = test::StepProbe<OrbitTransfer>;
        constexpr int kStages = 256, kCopies = 2;
        SqpSettings settings = tightSettings();
        settings.max_iterations = 2;
        const int rows = historyRows(settings.max_iterations);
        for (const bool evaluate_last_iterate : {true, false})
        {
            settings.evaluate_last_iterate = evaluate_last_iterate;
            DeviceBuffer<int> node_visits(std::size_t(kCopies) * rows * kStages), terminal_calls(kCopies * rows);
            SRE_CUDA(cudaMemset(node_visits.data(), 0, node_visits.size() * sizeof(int)));
            SRE_CUDA(cudaMemset(terminal_calls.data(), 0, terminal_calls.size() * sizeof(int)));
            const Probe::Data data{
                {OrbitTransfer::benchmark(kShortHorizon)}, kStages, rows, node_visits.data(), terminal_calls.data()};
            const std::vector<Outcome> outcomes =
                solveBatch<4, double, Probe>(kStages, kCopies, settings, kNoneDiverging, data);
            const std::vector<int> visits = node_visits.download(), calls = terminal_calls.download();
            for (int b = 0; b < kCopies; ++b)
            {
                const Outcome &outcome = outcomes[b];
                const int evaluated = int(outcome.objectives.size());
                EXPECT_EQ(outcome.status, kSqpCapped);
                for (int k = 0; k < rows; ++k)
                {
                    const auto first = visits.begin() + (std::size_t(b) * rows + k) * kStages;
                    EXPECT_EQ(std::count(first, first + kStages, int(k < evaluated)), kStages)
                        << "problem " << b << " step " << k;
                    EXPECT_EQ(calls[b * rows + k], int(k < evaluated)) << "problem " << b << " step " << k;
                }
            }
        }
    }

    TEST(OrbitSqp, TeamsSolveAsTheGridsLaunches)
    {
        constexpr int kTeamStages = 64, kGridBatch = 1024;
        const double kOptimumAgreement = SqpSettings{}.defect_tolerance;
        const std::vector<Outcome> grid = solveBatch<4>(kTeamStages, kGridBatch);
        const std::vector<Outcome> teams = solveBatch<4>(kTeamStages, 2);
        EXPECT_EQ(teams[0].iterations, grid[0].iterations);
        EXPECT_EQ(teams[0].steps, grid[0].steps);
        for (int b = 0; b < 2; ++b)
        {
            EXPECT_EQ(teams[b].status, kSqpConverged);
            EXPECT_NEAR(teams[b].objective, grid[b].objective, kOptimumAgreement * std::fabs(grid[b].objective));
        }
    }

    TEST(OrbitSqp, FloatTransformsTrackDouble)
    {
        constexpr double kFloatAgreement = 1e-5;
        SqpSettings settings;
        settings.krylov_tolerance = 1e-6;
        settings.min_iterations = settings.max_iterations = 6;
        const Outcome reference = solveBatch<4, double>(256, 1, settings)[0];
        const Outcome reduced = solveBatch<4, float>(256, 1, settings)[0];
        ASSERT_EQ(reduced.iterations, reference.iterations);
        for (int it = 0; it <= reference.iterations; ++it)
            EXPECT_NEAR(reduced.objectives[it], reference.objectives[it],
                        kFloatAgreement * std::fabs(reference.objectives[it]));
    }
} // namespace sre
