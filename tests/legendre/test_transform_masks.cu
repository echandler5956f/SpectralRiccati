#include "sre/legendre/legendre_transform.hpp"

#include "sre/runtime/device_buffer.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{
    constexpr int ViewModes = 2, Problems = 5, FieldsPerProblem = 3;
    constexpr double kUntouched = 7.0;

    std::vector<double> randomFields(std::size_t count)
    {
        std::mt19937_64 generator(11);
        std::normal_distribution<double> normal;
        std::vector<double> fields(count);
        for (double &value : fields) value = normal(generator);
        return fields;
    }

    // Three fields per problem force problem boundaries to straddle multi-field dense tiles and four-field cuFFT
    // chunks.
    class TransformMask : public ::testing::TestWithParam<int>
    {
    };

    TEST_P(TransformMask, SkipsMaskedProblemsOnly)
    {
        const int Stages = GetParam();
        const sre::GaussLegendreRule rule(Stages);
        const auto transform = sre::makeLegendreTransform(rule, ViewModes);
        const std::size_t count = std::size_t(Problems) * FieldsPerProblem * Stages;
        const std::size_t local_count = count / Stages * ViewModes * (Stages + 1);
        sre::DeviceBuffer<double> in(count), out(count), local(local_count);
        sre::DeviceBuffer<char> workspace(transform->get_workspace_bytes());
        in.upload(randomFields(count));
        sre::DeviceBuffer<int> flags(Problems);
        flags.upload({1, 0, 1, 0, 1});
        const sre::BatchItems all{Problems * FieldsPerProblem, FieldsPerProblem};
        const sre::BatchItems masked{Problems * FieldsPerProblem, FieldsPerProblem, {flags.data()}};

        using Call =
            void (*)(const sre::LegendreTransform &, const double *, double *, const sre::BatchItems &, char *);
        const Call calls[] = {
            [](const sre::LegendreTransform &t, const double *x, double *y, const sre::BatchItems &f, char *w)
            { t.synthesize(x, y, f, w, nullptr); },
            [](const sre::LegendreTransform &t, const double *x, double *y, const sre::BatchItems &f, char *w)
            { t.analyze(x, y, f, w, nullptr); },
            [](const sre::LegendreTransform &t, const double *x, double *y, const sre::BatchItems &f, char *w)
            { t.projectViews(x, y, f, w, nullptr); }};
        for (int c = 0; c < 3; ++c)
        {
            sre::DeviceBuffer<double> &target = c == 2 ? local : out;
            const std::size_t per_problem = target.size() / Problems;
            calls[c](*transform, in.data(), target.data(), all, workspace.data());
            const std::vector<double> reference = target.download();
            target.upload(std::vector<double>(target.size(), kUntouched));
            calls[c](*transform, in.data(), target.data(), masked, workspace.data());
            const std::vector<double> result = target.download();
            for (std::size_t e = 0; e < result.size(); ++e)
                EXPECT_EQ(result[e], e / per_problem % 2 ? kUntouched : reference[e]) << "call " << c << " entry " << e;
        }
    }

    TEST_P(TransformMask, RejectsOverwritingTheInput)
    {
        const sre::GaussLegendreRule rule(GetParam());
        const auto transform = sre::makeLegendreTransform(rule, ViewModes);
        sre::DeviceBuffer<double> buffer(std::size_t(ViewModes) * (GetParam() + 1));
        double *field = buffer.data();
        EXPECT_THROW(transform->synthesize(field, field, {1}, nullptr, nullptr), std::invalid_argument);
        EXPECT_THROW(transform->analyze(field, field, {1}, nullptr, nullptr), std::invalid_argument);
        EXPECT_THROW(transform->projectViews(field, field, {1}, nullptr, nullptr), std::invalid_argument);
    }
    INSTANTIATE_TEST_SUITE_P(Paths, TransformMask, ::testing::Values(64, 2560));
} // namespace
