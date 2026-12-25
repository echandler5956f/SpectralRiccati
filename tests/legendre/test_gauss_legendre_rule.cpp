#include "sre/legendre/dense_limit.hpp"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/legendre/legendre_constants.hpp"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/device_buffer.hpp"

#include "rule/device_rule.hpp"
#include "rule/host_rule.hpp"
#include "support/legendre_oracle.hpp"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace
{
    constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
    constexpr double kSumTolerance = 8 * kEpsilon;
    constexpr double kEigenTolerance = 1e-13;

    std::vector<double> download(const double *device, int count)
    {
        std::vector<double> host(count);
        SRE_CUDA(cudaMemcpy(host.data(), device, count * sizeof(double), cudaMemcpyDeviceToHost));
        return host;
    }

    class RuleTest : public ::testing::TestWithParam<int>
    {
    };

    TEST_P(RuleTest, ArraysAreConsistentToRounding)
    {
        const int s = GetParam();
        const sre::GaussLegendreRule rule(s);
        const auto nodes = download(rule.get_nodes(), s), complements = download(rule.get_complements(), s);
        const auto weights = download(rule.get_weights(), s), widths = download(rule.get_view_widths(), s + 1);
        long double weight_sum = 0, width_sum = 0;
        for (int i = 0; i < s; ++i)
        {
            weight_sum += weights[i];
            EXPECT_NEAR(nodes[i] + complements[i], 1.0, 4 * kEpsilon);
            EXPECT_DOUBLE_EQ(nodes[i], complements[s - 1 - i]);
            EXPECT_DOUBLE_EQ(weights[i], weights[s - 1 - i]);
            if (i > 0) EXPECT_LT(nodes[i - 1], nodes[i]);
        }
        for (int j = 0; j <= s; ++j)
        {
            width_sum += widths[j];
            const bool lower = 2 * j <= s;
            const double below = j == 0 ? 0.0 : (lower ? nodes[j - 1] : complements[j - 1]);
            const double above = j == s ? (lower ? 1.0 : 0.0) : (lower ? nodes[j] : complements[j]);
            EXPECT_NEAR(widths[j], lower ? above - below : below - above, 8 * kEpsilon * std::max(below, above));
        }
        EXPECT_NEAR(static_cast<double>(weight_sum), 1.0, kSumTolerance);
        EXPECT_NEAR(static_cast<double>(width_sum), 1.0, kSumTolerance);
    }

    TEST_P(RuleTest, IntegratesLowMonomials)
    {
        const int s = GetParam();
        const sre::GaussLegendreRule rule(s);
        const auto nodes = download(rule.get_nodes(), s), weights = download(rule.get_weights(), s);
        for (int power = 0; power < std::min(2 * s, 8); ++power)
        {
            long double sum = 0;
            for (int i = 0; i < s; ++i) sum += weights[i] * std::pow(static_cast<long double>(nodes[i]), power);
            EXPECT_NEAR(static_cast<double>(sum), 1.0 / (power + 1), kSumTolerance);
        }
    }

    TEST_P(RuleTest, MatchesTheJacobiMatrix)
    {
        const int s = GetParam();
        if (s > 256) GTEST_SKIP() << "the dense eigensolver is the reference only at small sizes";
        const sre::GaussLegendreRule rule(s);
        const auto nodes = download(rule.get_nodes(), s), weights = download(rule.get_weights(), s);
        Eigen::MatrixXd jacobi = Eigen::MatrixXd::Zero(s, s);
        for (int k = 0; k < s; ++k)
        {
            jacobi(k, k) = 0.5;
            if (k > 0) jacobi(k, k - 1) = jacobi(k - 1, k) = k * sre::integrationWeight<double>(k);
        }
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(jacobi);
        for (int i = 0; i < s; ++i)
        {
            EXPECT_NEAR(nodes[i], solver.eigenvalues()(i), kEigenTolerance);
            const double component = solver.eigenvectors()(0, i);
            EXPECT_NEAR(weights[i], component * component, kEigenTolerance);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Stages, RuleTest, ::testing::Values(1, 2, 3, 16, 17, 240, 255, 2048, 2049, 4096, 8191));
    constexpr double kOffsetTolerance = 5e-16;
    constexpr double kWeightTolerance = 8 * kEpsilon;

    TEST(DeviceRule, MatchesTheHostRuleAtTheDenseLimit)
    {
        const int s = sre::DenseMaxStages;
        sre::DeviceBuffer<double> offsets(s), nodes(s), complements(s), weights(s), widths(s + 1);
        sre::legendre::computeDeviceRule(
            s, {offsets.data(), nodes.data(), complements.data(), weights.data(), widths.data()}, nullptr);
        const sre::legendre::HostRule host = sre::legendre::computeHostRule(s);
        const auto device_offsets = offsets.download(), device_weights = weights.download();
        const long double grid_units = 2.0L * s / sre::test::kPi;
        for (int j = 0; j < s; ++j)
        {
            EXPECT_LT(static_cast<double>(std::fabs(device_offsets[j] - host.angle_offsets[j]) * grid_units),
                      kOffsetTolerance);
            EXPECT_NEAR(device_weights[j], static_cast<double>(host.weights[j]),
                        kWeightTolerance * static_cast<double>(host.weights[j]));
        }
    }

    class LargeRuleTest : public ::testing::TestWithParam<int>
    {
    };

    TEST_P(LargeRuleTest, MatchesNewtonAtSpotNodes)
    {
        const int s = GetParam();
        const sre::GaussLegendreRule rule(s);
        const auto nodes = download(rule.get_nodes(), s), complements = download(rule.get_complements(), s);
        const auto weights = download(rule.get_weights(), s), offsets = download(rule.get_angle_offsets(), s);
        std::mt19937 generator(9);
        std::uniform_int_distribution<int> anywhere(0, s - 1);
        for (int spot = 0; spot < 32; ++spot)
        {
            const int i = spot < 8 ? spot : (spot < 16 ? s - 1 - (spot - 8) : anywhere(generator));
            const bool lower = 2 * i < s;
            const double near = lower ? nodes[i] : complements[i];
            const sre::test::Node node = sre::test::refineNode(s, lower, near);
            EXPECT_NEAR(near, static_cast<double>(node.point.near), 4 * kEpsilon * near) << "node " << i;
            EXPECT_NEAR(weights[i], static_cast<double>(node.weight), kWeightTolerance * weights[i]) << "node " << i;
            const int low = lower ? i : s - 1 - i;
            const long double theta =
                (4.0L * low + 3.0L) * sre::test::kPi / (4.0L * s + 2.0L) + (lower ? offsets[i] : -offsets[i]);
            const long double sine = std::sin(0.5L * theta);
            EXPECT_NEAR(near, static_cast<double>(sine * sine), 4 * kEpsilon * near) << "node " << i;
        }
    }

    INSTANTIATE_TEST_SUITE_P(Stages, LargeRuleTest, ::testing::Values(4096, 1 << 20, 1 << 23));
} // namespace
