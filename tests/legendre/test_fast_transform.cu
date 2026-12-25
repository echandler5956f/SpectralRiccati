#include "dense/dense_transform.hpp"
#include "fast/fast_transform.hpp"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/device_buffer.hpp"
#include "support/legendre_oracle.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <tuple>
#include <vector>

namespace
{
    constexpr double kAgreementTolerance = 1e-14;
    constexpr double kRoundTripTolerance = 1.5e-14;
    constexpr int ViewModes = 3;
    constexpr int Fields = 11;

    std::vector<double> randomFields(std::size_t count, unsigned seed)
    {
        std::mt19937_64 generator(seed);
        std::normal_distribution<double> normal;
        std::vector<double> fields(count);
        for (double &value : fields) value = normal(generator);
        return fields;
    }

    double relativeDifference(const std::vector<double> &a, const std::vector<double> &b)
    {
        long double difference = 0, norm = 0;
        for (std::size_t n = 0; n < a.size(); ++n) difference += (a[n] - b[n]) * (a[n] - b[n]), norm += b[n] * b[n];
        return static_cast<double>(std::sqrt(difference / norm));
    }

    struct Outputs
    {
        std::vector<double> values, modes, local;
    };

    Outputs run(const sre::LegendreTransform &transform, int stages, int view_modes, const std::vector<double> &modes,
                const std::vector<double> &nodal)
    {
        sre::DeviceBuffer<double> in_modes(modes.size()), in_nodal(nodal.size()), values(modes.size()),
            back(modes.size()), local(modes.size() / stages * view_modes * (stages + 1));
        sre::DeviceBuffer<char> workspace(transform.get_workspace_bytes());
        in_modes.upload(modes);
        in_nodal.upload(nodal);
        transform.synthesize(in_modes.data(), values.data(), {Fields}, workspace.data(), nullptr);
        transform.analyze(in_nodal.data(), back.data(), {Fields}, workspace.data(), nullptr);
        transform.projectViews(in_modes.data(), local.data(), {Fields}, workspace.data(), nullptr);
        return {values.download(), back.download(), local.download()};
    }

    std::vector<double> download(const double *device, std::size_t count)
    {
        std::vector<double> host(count);
        SRE_CUDA(cudaMemcpy(host.data(), device, count * sizeof(double), cudaMemcpyDeviceToHost));
        return host;
    }

    class CrossoverTest : public ::testing::TestWithParam<std::tuple<int, int>>
    {
    };

    TEST_P(CrossoverTest, FastPathMatchesDensePath)
    {
        const auto [stages, view_modes] = GetParam();
        const sre::GaussLegendreRule rule(stages);
        const sre::legendre::FastTransform fast(rule, view_modes);
        const sre::legendre::DenseTransform<double> dense({stages, view_modes});
        const std::vector<double> modes = randomFields(static_cast<std::size_t>(Fields) * stages, 1);
        const std::vector<double> nodal = randomFields(modes.size(), 2);
        const Outputs a = run(fast, stages, view_modes, modes, nodal), b = run(dense, stages, view_modes, modes, nodal);
        const double synthesis = relativeDifference(a.values, b.values),
                     analysis = relativeDifference(a.modes, b.modes);
        const double views = relativeDifference(a.local, b.local);
        std::printf("  s = %d, rho = %d: fast against dense: synthesize %.1e, analyze %.1e, projectViews %.1e\n",
                    stages, view_modes, synthesis, analysis, views);
        EXPECT_LT(synthesis, kAgreementTolerance);
        EXPECT_LT(analysis, kAgreementTolerance);
        EXPECT_LT(views, kAgreementTolerance);
    }

    INSTANTIATE_TEST_SUITE_P(Shapes, CrossoverTest,
                             ::testing::Values(std::tuple{2048, 3}, std::tuple{2100, 1}, std::tuple{2501, 3},
                                               std::tuple{3125, 12}));

    class LargeTransformTest : public ::testing::TestWithParam<std::tuple<int, int>>
    {
    };

    TEST_P(LargeTransformTest, AnalysisInvertsSynthesis)
    {
        const auto [stages, fields] = GetParam();
        const sre::GaussLegendreRule rule(stages);
        const auto transform = sre::makeLegendreTransform(rule, ViewModes);
        sre::DeviceBuffer<char> workspace(transform->get_workspace_bytes());
        const std::vector<double> modes = randomFields(static_cast<std::size_t>(fields) * stages, 3);
        sre::DeviceBuffer<double> in(modes.size()), values(modes.size()), back(modes.size());
        in.upload(modes);
        transform->synthesize(in.data(), values.data(), {fields}, workspace.data(), nullptr);
        transform->analyze(values.data(), back.data(), {fields}, workspace.data(), nullptr);
        const double round_trip = relativeDifference(back.download(), modes);
        std::printf("  s = %d: round trip %.1e\n", stages, round_trip);
        EXPECT_LT(round_trip, kRoundTripTolerance);
    }

    // The range 2^-70 through 2^100 keeps both words of the double-float Legendre-Chebyshev connection clear of FP32
    // underflow and overflow.
    TEST(FastTransformRange, RoundTripHoldsAcrossMagnitudes)
    {
        constexpr int Stages = 1 << 16, RangeFields = 4;
        const sre::GaussLegendreRule rule(Stages);
        const auto transform = sre::makeLegendreTransform(rule, ViewModes);
        sre::DeviceBuffer<char> workspace(transform->get_workspace_bytes());
        const std::vector<double> unit = randomFields(static_cast<std::size_t>(RangeFields) * Stages, 13);
        sre::DeviceBuffer<double> in(unit.size()), values(unit.size()), back(unit.size());
        for (int power : {-70, -35, 50, 100})
        {
            std::vector<double> modes(unit);
            for (double &value : modes) value = std::ldexp(value, power);
            in.upload(modes);
            transform->synthesize(in.data(), values.data(), {RangeFields}, workspace.data(), nullptr);
            transform->analyze(values.data(), back.data(), {RangeFields}, workspace.data(), nullptr);
            EXPECT_LT(relativeDifference(back.download(), modes), kRoundTripTolerance)
                << "fields scaled by 2^" << power;
        }
    }

    TEST_P(LargeTransformTest, LinearModeHasItsClosedForms)
    {
        const auto [stages, fields] = GetParam();
        const sre::GaussLegendreRule rule(stages);
        const auto transform = sre::makeLegendreTransform(rule, ViewModes);
        sre::DeviceBuffer<char> workspace(transform->get_workspace_bytes());
        std::vector<double> linear(static_cast<std::size_t>(fields) * stages, 0.0);
        for (int f = 0; f < fields; ++f) linear[static_cast<std::size_t>(f) * stages + 1] = 1.0;
        sre::DeviceBuffer<double> in(linear.size()), values(linear.size()),
            local(static_cast<std::size_t>(fields) * ViewModes * (stages + 1));
        in.upload(linear);
        transform->synthesize(in.data(), values.data(), {fields}, workspace.data(), nullptr);
        transform->projectViews(in.data(), local.data(), {fields}, workspace.data(), nullptr);
        const std::vector<double> nodes = download(rule.get_nodes(), stages),
                                  complements = download(rule.get_complements(), stages);
        const std::vector<double> widths = download(rule.get_view_widths(), stages + 1);
        const std::vector<double> computed = values.download(), modes = local.download();
        const double root3 = std::sqrt(3.0);
        const std::size_t last = static_cast<std::size_t>(fields - 1);
        double worst_value = 0.0, worst_mean = 0.0, worst_width = 0.0, worst_rest = 0.0;
        for (int i = 0; i < stages; ++i)
            worst_value =
                std::max(worst_value, std::fabs(computed[last * stages + i] - root3 * (nodes[i] - complements[i])));
        const double *field = modes.data() + last * ViewModes * (stages + 1);
        for (int j = 0; j <= stages; ++j)
        {
            const double above = j == stages ? 1.0 : nodes[j], below_complement = j == 0 ? 1.0 : complements[j - 1];
            worst_mean = std::max(worst_mean, std::fabs(field[j] - root3 * (above - below_complement)));
            worst_width = std::max(worst_width, std::fabs(field[stages + 1 + j] - widths[j]));
            worst_rest = std::max(worst_rest, std::fabs(field[2 * (stages + 1) + j]));
        }
        std::printf("  s = %d: linear mode: values %.1e, view means %.1e, widths %.1e, second mode %.1e\n", stages,
                    worst_value, worst_mean, worst_width, worst_rest);
        EXPECT_LT(std::max({worst_value, worst_mean, worst_width, worst_rest}), kAgreementTolerance * root3);
    }

    INSTANTIATE_TEST_SUITE_P(Shapes, LargeTransformTest,
                             ::testing::Values(std::tuple{5001, 11}, std::tuple{1 << 16, 11}, std::tuple{1 << 20, 11},
                                               std::tuple{1 << 23, 2}));

    TEST(FastViewModes, MatchPerViewQuadratureAtSpotViews)
    {
        constexpr int Stages = 1 << 17, ReferencePoints = 24;
        const sre::GaussLegendreRule rule(Stages);
        const auto transform = sre::makeLegendreTransform(rule, ViewModes);
        sre::DeviceBuffer<char> workspace(transform->get_workspace_bytes());
        const std::vector<double> modes = randomFields(Stages, 6);
        sre::DeviceBuffer<double> in(modes.size()), local(static_cast<std::size_t>(ViewModes) * (Stages + 1));
        in.upload(modes);
        transform->projectViews(in.data(), local.data(), {1}, workspace.data(), nullptr);
        const std::vector<double> computed = local.download();
        const std::vector<double> nodes = download(rule.get_nodes(), Stages),
                                  complements = download(rule.get_complements(), Stages);
        const sre::test::UnitGauss quadrature = sre::test::unitGauss(ReferencePoints);
        const auto end = [&](int node) -> sre::test::Point
        {
            if (node < 0) return {0, true};
            if (node >= Stages) return {0, false};
            const bool lower = 2 * node < Stages;
            return sre::test::refineNode(Stages, lower, lower ? nodes[node] : complements[node]).point;
        };
        std::mt19937 generator(12);
        std::uniform_int_distribution<int> anywhere(0, Stages);
        std::vector<int> views = {0, 1, 2, Stages - 2, Stages - 1, Stages, Stages / 2 - 1, Stages / 2, Stages / 2 + 1};
        for (int n = 0; n < 12; ++n) views.push_back(anywhere(generator));
        long double worst = 0, scale = 0;
        for (int v : views)
        {
            const sre::test::View view = sre::test::viewBetween(end(v - 1), end(v));
            long double reference[ViewModes] = {};
            for (int r = 0; r < ReferencePoints; ++r)
            {
                const std::vector<long double> phi =
                    sre::test::modesAt(sre::test::viewPoint(view, quadrature.points[r]), Stages);
                long double value = 0;
                for (int k = 0; k < Stages; ++k) value += phi[k] * modes[k];
                for (int k = 0; k < ViewModes; ++k)
                    reference[k] += quadrature.weights[r] * sre::test::localMode(k, quadrature.points[r]) * value;
            }
            for (int k = 0; k < ViewModes; ++k)
            {
                scale = std::max(scale, std::fabs(reference[k]));
                worst =
                    std::max(worst, std::fabs(computed[static_cast<std::size_t>(k) * (Stages + 1) + v] - reference[k]));
            }
        }
        std::printf("  s = 2^17: view modes at %zu spot views: worst error %.1e of the largest mode\n", views.size(),
                    static_cast<double>(worst / scale));
        EXPECT_LT(static_cast<double>(worst / scale), kAgreementTolerance);
    }

    __global__ void loopControl(int *remaining, cudaGraphConditionalHandle handle)
    {
        *remaining -= 1;
        cudaGraphSetConditional(handle, *remaining > 0 ? 1 : 0);
    }

    TEST(FastTransformCapture, RunsInsideAConditionalBody)
    {
        constexpr int Stages = 4096;
        const sre::GaussLegendreRule rule(Stages);
        const auto transform = sre::makeLegendreTransform(rule, ViewModes);
        sre::DeviceBuffer<char> workspace(transform->get_workspace_bytes());
        const std::vector<double> modes = randomFields(static_cast<std::size_t>(Fields) * Stages, 5);
        sre::DeviceBuffer<double> in(modes.size()), values(modes.size()), back(modes.size()),
            local(modes.size() / Stages * ViewModes * (Stages + 1));
        in.upload(modes);
        cudaStream_t stream;
        SRE_CUDA(cudaStreamCreate(&stream));
        const auto calls = [&]
        {
            transform->synthesize(in.data(), values.data(), {Fields}, workspace.data(), stream);
            transform->analyze(values.data(), back.data(), {Fields}, workspace.data(), stream);
            transform->projectViews(back.data(), local.data(), {Fields}, workspace.data(), stream);
        };
        calls();
        SRE_CUDA(cudaStreamSynchronize(stream));
        const std::vector<double> direct_back = back.download(), direct_local = local.download();

        sre::DeviceBuffer<int> remaining(1);
        cudaGraph_t graph;
        SRE_CUDA(cudaGraphCreate(&graph, 0));
        cudaGraphConditionalHandle handle;
        SRE_CUDA(cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault));
        cudaGraphNodeParams parameters = {cudaGraphNodeTypeConditional};
        parameters.conditional.handle = handle;
        parameters.conditional.type = cudaGraphCondTypeWhile;
        parameters.conditional.size = 1;
        cudaGraphNode_t node;
        SRE_CUDA(cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &parameters));
        SRE_CUDA(cudaStreamBeginCaptureToGraph(stream, parameters.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                               cudaStreamCaptureModeGlobal));
        calls();
        loopControl<<<1, 1, 0, stream>>>(remaining.data(), handle);
        SRE_CUDA(cudaStreamEndCapture(stream, nullptr));
        cudaGraphExec_t executable;
        SRE_CUDA(cudaGraphInstantiate(&executable, graph, 0));
        remaining.upload({2});
        SRE_CUDA(cudaMemset(back.data(), 0, back.size() * sizeof(double)));
        SRE_CUDA(cudaMemset(local.data(), 0, local.size() * sizeof(double)));
        SRE_CUDA(cudaGraphLaunch(executable, stream));
        SRE_CUDA(cudaStreamSynchronize(stream));
        EXPECT_EQ(remaining.download()[0], 0);
        EXPECT_EQ(back.download(), direct_back);
        EXPECT_EQ(local.download(), direct_local);
        SRE_CUDA(cudaGraphExecDestroy(executable));
        SRE_CUDA(cudaGraphDestroy(graph));
        SRE_CUDA(cudaStreamDestroy(stream));
    }
} // namespace
