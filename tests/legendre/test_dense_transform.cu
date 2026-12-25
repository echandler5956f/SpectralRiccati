#include "sre/legendre/legendre_transform.hpp"
#include "sre/legendre/view_quadrature.hpp"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/device_buffer.hpp"

#include "support/legendre_oracle.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

namespace
{
    using sre::test::Point;
    using sre::test::Real;

    constexpr double kProductTolerance = 2e-14;
    constexpr int ReferencePoints = 24;
    constexpr int ReferenceFields = 3;

    std::vector<double> download(const double *device, std::size_t count)
    {
        std::vector<double> host(count);
        SRE_CUDA(cudaMemcpy(host.data(), device, count * sizeof(double), cudaMemcpyDeviceToHost));
        return host;
    }

    sre::DeviceBuffer<double> upload(const std::vector<double> &host)
    {
        sre::DeviceBuffer<double> device(host.size());
        device.upload(host);
        return device;
    }

    std::vector<double> randomFields(std::size_t count, unsigned seed)
    {
        std::mt19937_64 generator(seed);
        std::normal_distribution<double> normal;
        std::vector<double> fields(count);
        for (double &value : fields) value = normal(generator);
        return fields;
    }

    double relativeError(const std::vector<double> &computed, const std::vector<Real> &reference)
    {
        Real error = 0, norm = 0;
        for (std::size_t n = 0; n < reference.size(); ++n)
            error += (computed[n] - reference[n]) * (computed[n] - reference[n]), norm += reference[n] * reference[n];
        return static_cast<double>(std::sqrt(error / norm));
    }

    class DenseTransformTest : public ::testing::TestWithParam<std::tuple<int, int, int>>
    {
    protected:
        DenseTransformTest()
            : stages_(std::get<0>(GetParam())), view_modes_(std::get<1>(GetParam())), fields_(std::get<2>(GetParam())),
              rule_(stages_), transform_(sre::makeLegendreTransform(rule_, view_modes_)),
              nodes_(download(rule_.get_nodes(), stages_)), complements_(download(rule_.get_complements(), stages_)),
              points_(sre::test::refineNodes(nodes_, complements_)),
              modes_(randomFields(static_cast<std::size_t>(fields_) * stages_, 7))
        {
        }

        std::vector<double> synthesize(const std::vector<double> &modes) const
        {
            const auto in = upload(modes);
            sre::DeviceBuffer<double> out(modes.size());
            transform_->synthesize(in.data(), out.data(), {fields_}, nullptr, nullptr);
            return out.download();
        }
        std::vector<double> analyze(const std::vector<double> &values) const
        {
            const auto in = upload(values);
            sre::DeviceBuffer<double> out(values.size());
            transform_->analyze(in.data(), out.data(), {fields_}, nullptr, nullptr);
            return out.download();
        }
        std::vector<double> projectViews(const std::vector<double> &modes) const
        {
            const auto in = upload(modes);
            sre::DeviceBuffer<double> out(static_cast<std::size_t>(fields_) * view_modes_ * (stages_ + 1));
            transform_->projectViews(in.data(), out.data(), {fields_}, nullptr, nullptr);
            return out.download();
        }

        int stages_, view_modes_, fields_;
        sre::GaussLegendreRule rule_;
        std::unique_ptr<sre::LegendreTransform> transform_;
        std::vector<double> nodes_, complements_;
        std::vector<Point> points_;
        std::vector<double> modes_;
    };

    TEST_P(DenseTransformTest, SynthesisMatchesLongDouble)
    {
        std::vector<Real> reference(modes_.size());
        for (int i = 0; i < stages_; ++i)
        {
            const std::vector<Real> phi = sre::test::modesAt(points_[i], stages_);
            for (int f = 0; f < fields_; ++f)
            {
                Real value = 0;
                for (int k = 0; k < stages_; ++k) value += phi[k] * modes_[static_cast<std::size_t>(f) * stages_ + k];
                reference[static_cast<std::size_t>(f) * stages_ + i] = value;
            }
        }
        EXPECT_LT(relativeError(synthesize(modes_), reference), kProductTolerance);
    }

    TEST_P(DenseTransformTest, AnalysisInvertsAndTransposesSynthesis)
    {
        const std::vector<double> values = synthesize(modes_);
        EXPECT_LT(relativeError(analyze(values), std::vector<Real>(modes_.begin(), modes_.end())), kProductTolerance);
        const std::vector<double> weights = download(rule_.get_weights(), stages_);
        const std::vector<double> other = randomFields(modes_.size(), 11);
        const std::vector<double> other_modes = analyze(other);
        Real left = 0, right = 0, scale = 0;
        for (std::size_t n = 0; n < modes_.size(); ++n)
        {
            left += static_cast<Real>(weights[n % stages_]) * values[n] * other[n];
            right += static_cast<Real>(modes_[n]) * other_modes[n];
            scale += std::fabs(modes_[n] * other_modes[n]);
        }
        EXPECT_LT(static_cast<double>(std::fabs(left - right) / scale), kProductTolerance);
    }

    TEST_P(DenseTransformTest, LinearModeHasItsClosedForms)
    {
        if (stages_ < 2) GTEST_SKIP() << "one stage carries no linear mode";
        std::vector<double> linear(modes_.size(), 0.0);
        for (int f = 0; f < fields_; ++f) linear[static_cast<std::size_t>(f) * stages_ + 1] = 1.0;
        const std::vector<double> values = synthesize(linear), local = projectViews(linear);
        const std::vector<double> widths = download(rule_.get_view_widths(), stages_ + 1);
        const double root3 = std::sqrt(3.0);
        for (int f : {0, fields_ - 1})
        {
            for (int i = 0; i < stages_; ++i)
                EXPECT_NEAR(values[static_cast<std::size_t>(f) * stages_ + i], root3 * (nodes_[i] - complements_[i]),
                            kProductTolerance);
            const double *field = local.data() + static_cast<std::size_t>(f) * view_modes_ * (stages_ + 1);
            for (int j = 0; j <= stages_; ++j)
            {
                const double above = j == stages_ ? 1.0 : nodes_[j],
                             below_complement = j == 0 ? 1.0 : complements_[j - 1];
                EXPECT_NEAR(field[j], root3 * (above - below_complement), kProductTolerance);
                if (view_modes_ > 1) EXPECT_NEAR(field[stages_ + 1 + j], widths[j], kProductTolerance);
                for (int k = 2; k < view_modes_; ++k) EXPECT_NEAR(field[k * (stages_ + 1) + j], 0.0, kProductTolerance);
            }
        }
    }

    TEST_P(DenseTransformTest, ViewModesMatchPerViewQuadrature)
    {
        const int checked = std::min(fields_, ReferenceFields);
        const std::vector<double> local = projectViews(modes_);
        const std::size_t per_field = static_cast<std::size_t>(view_modes_) * (stages_ + 1);
        const std::vector<Real> reference =
            sre::test::viewModes(points_, modes_, checked, view_modes_, ReferencePoints);
        Real scale = 0, worst = 0;
        for (std::size_t n = 0; n < checked * per_field; ++n)
            scale = std::max(scale, std::fabs(reference[n])),
            worst = std::max(worst, std::fabs(local[n] - reference[n]));
        EXPECT_LT(static_cast<double>(worst / scale), kProductTolerance);
        const std::vector<double> last_modes(modes_.end() - stages_, modes_.end());
        const std::vector<Real> last = sre::test::viewModes(points_, last_modes, 1, view_modes_, ReferencePoints);
        worst = 0;
        for (std::size_t n = 0; n < per_field; ++n)
            worst = std::max(worst, std::fabs(local[(fields_ - 1) * per_field + n] - last[n]));
        EXPECT_LT(static_cast<double>(worst / scale), kProductTolerance);
    }

    INSTANTIATE_TEST_SUITE_P(Shapes, DenseTransformTest,
                             ::testing::Values(std::tuple{1, 1, 1}, std::tuple{2, 2, 3}, std::tuple{3, 3, 11},
                                               std::tuple{16, 3, 11}, std::tuple{17, 5, 5}, std::tuple{64, 12, 2},
                                               std::tuple{240, 3, 28}, std::tuple{240, 1, 200}, std::tuple{255, 4, 13},
                                               std::tuple{2048, 3, 3}, std::tuple{2048, 2, 28}));

    TEST(LegendreOracle, AgreesWithTheStandardLibrary)
    {
        for (Real c : {0.03L, 0.3L, 0.5L, 0.77L})
        {
            const bool lower = c <= 0.5L;
            const std::vector<Real> phi = sre::test::modesAt({lower ? c : 1 - c, lower}, 40);
            for (int k = 0; k < 40; ++k)
                EXPECT_NEAR(static_cast<double>(phi[k]), static_cast<double>(sre::test::localMode(k, c)), 1e-14);
        }
    }

    TEST(ViewQuadrature, RuleIsExactToRoundingForManyLocalModes)
    {
        constexpr int Stages = 64, MostViewModes = 12, ExactPoints = 40;
        const sre::GaussLegendreRule rule(Stages);
        const auto points =
            sre::test::refineNodes(download(rule.get_nodes(), Stages), download(rule.get_complements(), Stages));
        const std::vector<double> modes = randomFields(Stages, 3);
        const std::vector<Real> exact = sre::test::viewModes(points, modes, 1, MostViewModes, ExactPoints);
        Real scale = 0;
        for (Real value : exact) scale = std::max(scale, std::fabs(value));
        for (int view_modes = 1; view_modes <= MostViewModes; ++view_modes)
        {
            const std::vector<Real> sampled =
                sre::test::viewModes(points, modes, 1, view_modes, sre::viewQuadraturePoints(view_modes));
            Real worst = 0;
            for (std::size_t n = 0; n < sampled.size(); ++n) worst = std::max(worst, std::fabs(sampled[n] - exact[n]));
            EXPECT_LT(static_cast<double>(worst / scale), 4e-15) << view_modes << " local modes";
        }
    }

    __global__ void loopControl(int *remaining, cudaGraphConditionalHandle handle)
    {
        *remaining -= 1;
        cudaGraphSetConditional(handle, *remaining > 0 ? 1 : 0);
    }

    TEST(DenseTransformCapture, RunsInsideAConditionalBody)
    {
        constexpr int Stages = 240, ViewModes = 3, Fields = 28;
        const sre::GaussLegendreRule rule(Stages);
        const auto transform = sre::makeLegendreTransform(rule, ViewModes);
        const std::vector<double> modes = randomFields(static_cast<std::size_t>(Fields) * Stages, 5);
        auto in = upload(modes);
        sre::DeviceBuffer<double> values(modes.size()), back(modes.size()),
            local(modes.size() / Stages * ViewModes * (Stages + 1));
        cudaStream_t stream;
        SRE_CUDA(cudaStreamCreate(&stream));
        transform->synthesize(in.data(), values.data(), {Fields}, nullptr, stream);
        transform->analyze(values.data(), back.data(), {Fields}, nullptr, stream);
        transform->projectViews(back.data(), local.data(), {Fields}, nullptr, stream);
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
        transform->synthesize(in.data(), values.data(), {Fields}, nullptr, stream);
        transform->analyze(values.data(), back.data(), {Fields}, nullptr, stream);
        transform->projectViews(back.data(), local.data(), {Fields}, nullptr, stream);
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
