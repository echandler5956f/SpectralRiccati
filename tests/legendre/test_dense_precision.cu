#include "sre/legendre/legendre_transform.hpp"

#include "sre/runtime/device_buffer.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace
{
    constexpr int ViewModes = 2, Fields = 12;

    struct Outputs
    {
        std::vector<double> values, modes, local;
    };

    Outputs transformed(const sre::LegendreTransform &transform, int stages)
    {
        const std::size_t count = std::size_t(Fields) * stages;
        std::mt19937_64 generator(3);
        std::normal_distribution<double> normal;
        std::vector<double> fields(count);
        for (double &value : fields) value = normal(generator);
        sre::DeviceBuffer<double> in(count), out(count), local(std::size_t(Fields) * ViewModes * (stages + 1));
        in.upload(fields);
        Outputs outputs;
        transform.synthesize(in.data(), out.data(), {Fields}, nullptr, nullptr);
        outputs.values = out.download();
        transform.analyze(in.data(), out.data(), {Fields}, nullptr, nullptr);
        outputs.modes = out.download();
        transform.projectViews(in.data(), local.data(), {Fields}, nullptr, nullptr);
        outputs.local = local.download();
        return outputs;
    }

    double relativeDifference(const std::vector<double> &a, const std::vector<double> &b)
    {
        double difference = 0, norm = 0;
        for (std::size_t e = 0; e < a.size(); ++e) difference += (a[e] - b[e]) * (a[e] - b[e]), norm += b[e] * b[e];
        return std::sqrt(difference / norm);
    }

    template <class Real>
    void expectCloseToDouble(double tolerance)
    {
        for (int stages : {256, 1000})
        {
            const sre::GaussLegendreRule rule(stages);
            const Outputs reference = transformed(*sre::makeLegendreTransform(rule, ViewModes), stages);
            const Outputs reduced = transformed(*sre::makeLegendreTransform<Real>(rule, ViewModes), stages);
            EXPECT_LT(relativeDifference(reduced.values, reference.values), tolerance) << stages;
            EXPECT_LT(relativeDifference(reduced.modes, reference.modes), tolerance) << stages;
            EXPECT_LT(relativeDifference(reduced.local, reference.local), tolerance) << stages;
        }
    }

    TEST(DenseTransformPrecision, FloatIsWithinMicroRelative) { expectCloseToDouble<float>(1e-6); }

    TEST(DenseTransformPrecision, DoubleFloatIsNearDouble) { expectCloseToDouble<sre::DoubleFloat>(1e-13); }
} // namespace
