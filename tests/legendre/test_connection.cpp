#include "fast/connection.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

namespace
{
    using Real = long double;
    constexpr Real kPi = 3.141592653589793238462643383279502884L;
    constexpr double kConnectionTolerance = 8e-15;
    constexpr int Fields = 11;

    struct DenseConnection
    {
        explicit DenseConnection(int modes) : lambda(modes + 1)
        {
            lambda[0] = std::sqrt(kPi);
            for (int z = 0; z < modes; ++z) lambda[z + 1] = lambda[z] * (z + 0.5L) / (z + 1.0L);
        }
        Real entry(int n, int k) const
        {
            return (n == 0 ? 1 : 2) / kPi * lambda[(k - n) / 2] * lambda[(k + n) / 2] * (k % 2 ? -1 : 1) *
                   std::sqrt(Real(2 * k + 1));
        }
        std::vector<Real> lambda;
    };

    class ConnectionTest : public ::testing::TestWithParam<int>
    {
    };

    TEST_P(ConnectionTest, MatchesTheDenseSumsBothWays)
    {
        const int modes = GetParam();
        const sre::legendre::Connection connection(modes);
        sre::DeviceBuffer<double> expansions(connection.get_expansion_count());
        const DenseConnection dense(modes);
        std::mt19937_64 generator(2);
        std::normal_distribution<double> normal;
        std::vector<double> in(static_cast<std::size_t>(Fields) * modes);
        for (double &value : in) value = normal(generator);
        sre::DeviceBuffer<double> device_in(in.size()), forward(in.size()), transposed(in.size());
        device_in.upload(in);
        connection.toChebyshev({device_in.data(), modes, 1}, {forward.data(), modes, 1}, Fields, expansions.data(),
                               nullptr);
        connection.fromChebyshev({device_in.data(), modes, 1}, {transposed.data(), modes, 1},
                                 sre::legendre::wholeChunk(Fields), expansions.data(), nullptr);
        const std::vector<double> chebyshev = forward.download(), legendre = transposed.download();
        for (int f : {0, Fields - 1})
        {
            const double *a = in.data() + static_cast<std::size_t>(f) * modes;
            Real forward_error = 0, forward_norm = 0, transposed_error = 0, transposed_norm = 0;
            for (int n = 0; n < modes; ++n)
            {
                Real sum = 0;
                for (int k = n; k < modes; k += 2) sum += dense.entry(n, k) * a[k];
                forward_error += (chebyshev[static_cast<std::size_t>(f) * modes + n] - sum) *
                                 (chebyshev[static_cast<std::size_t>(f) * modes + n] - sum);
                forward_norm += sum * sum;
            }
            for (int k = 0; k < modes; ++k)
            {
                Real sum = 0;
                for (int n = k % 2; n <= k; n += 2) sum += dense.entry(n, k) * a[n];
                transposed_error += (legendre[static_cast<std::size_t>(f) * modes + k] - sum) *
                                    (legendre[static_cast<std::size_t>(f) * modes + k] - sum);
                transposed_norm += sum * sum;
            }
            const double forward_relative = static_cast<double>(std::sqrt(forward_error / forward_norm)),
                         transposed_relative = static_cast<double>(std::sqrt(transposed_error / transposed_norm));
            std::printf("  %d modes, field %d: forward %.1e, transposed %.1e\n", modes, f, forward_relative,
                        transposed_relative);
            EXPECT_LT(forward_relative, kConnectionTolerance) << "field " << f;
            EXPECT_LT(transposed_relative, kConnectionTolerance) << "field " << f;
        }
    }

    INSTANTIATE_TEST_SUITE_P(Modes, ConnectionTest, ::testing::Values(2049, 4096, 5001, 20000));

    TEST(ConnectionLayout, StridedFieldsMatchPlainOnes)
    {
        constexpr int Modes = 5001, LayoutFields = 3, Stride = 2;
        constexpr long Pitch = Stride * Modes + 7;
        const sre::legendre::Connection connection(Modes);
        sre::DeviceBuffer<double> expansions(connection.get_expansion_count());
        std::mt19937_64 generator(9);
        std::normal_distribution<double> normal;
        std::vector<double> plain(static_cast<std::size_t>(LayoutFields) * Modes),
            strided(static_cast<std::size_t>(LayoutFields) * Pitch, 0.0);
        for (int f = 0; f < LayoutFields; ++f)
            for (int n = 0; n < Modes; ++n)
                plain[static_cast<std::size_t>(f) * Modes + n] = strided[f * Pitch + n * Stride] = normal(generator);
        sre::DeviceBuffer<double> plain_in(plain.size()), strided_in(strided.size()), plain_out(plain.size()),
            strided_out(strided.size()), from_strided(plain.size());
        plain_in.upload(plain);
        strided_in.upload(strided);
        connection.toChebyshev({plain_in.data(), Modes, 1}, {plain_out.data(), Modes, 1}, LayoutFields,
                               expansions.data(), nullptr);
        connection.toChebyshev({plain_in.data(), Modes, 1}, {strided_out.data(), Pitch, Stride}, LayoutFields,
                               expansions.data(), nullptr);
        connection.toChebyshev({strided_in.data(), Pitch, Stride}, {from_strided.data(), Modes, 1}, LayoutFields,
                               expansions.data(), nullptr);
        const std::vector<double> expected = plain_out.download(), written = strided_out.download();
        EXPECT_EQ(from_strided.download(), expected);
        for (int f = 0; f < LayoutFields; ++f)
            for (int n = 0; n < Modes; ++n)
                ASSERT_EQ(written[f * Pitch + n * Stride], expected[static_cast<std::size_t>(f) * Modes + n])
                    << "field " << f << ", entry " << n;
    }

    // Switching from the two-term Wallis recurrence to an eight-term asymptotic expansion at z = 512 prevents linear
    // recurrence drift at 2^23 modes.
    constexpr int kSeriesStart = 512;
    Real lambdaSeries(Real z)
    {
        const Real r = 1 / z;
        return std::sqrt(r) *
               (1 + r * (-1.0L / 8 +
                         r * (1.0L / 128 +
                              r * (5.0L / 1024 +
                                   r * (-21.0L / 32768 + r * (-399.0L / 262144 +
                                                              r * (869.0L / 4194304 + r * (39325.0L / 33554432))))))));
    }
    std::vector<Real> lambdaTable(int count)
    {
        std::vector<Real> lambda(count);
        lambda[0] = std::sqrt(kPi);
        for (int z = 0; z + 1 < std::min(count, kSeriesStart + 1); ++z)
            lambda[z + 1] = lambda[z] * (z + 0.5L) / (z + 1.0L);
        EXPECT_NEAR(static_cast<double>(lambda[kSeriesStart] / lambdaSeries(kSeriesStart) - 1), 0.0, 1e-17);
        for (int z = kSeriesStart; z < count; ++z) lambda[z] = lambdaSeries(z);
        return lambda;
    }

    TEST(ConnectionDepth, MatchesSpotSumsBothWays)
    {
        constexpr int Modes = 1 << 23, DepthFields = 5, RandomSpots = 20;
        const sre::legendre::Connection connection(Modes);
        sre::DeviceBuffer<double> expansions(connection.get_expansion_count());
        const std::vector<Real> lambda = lambdaTable(Modes);
        std::mt19937_64 generator(7);
        std::normal_distribution<double> normal;
        std::vector<double> in(static_cast<std::size_t>(DepthFields) * Modes);
        for (double &value : in) value = normal(generator);
        sre::DeviceBuffer<double> device_in(in.size()), forward(in.size()), transposed(in.size());
        device_in.upload(in);
        connection.toChebyshev({device_in.data(), Modes, 1}, {forward.data(), Modes, 1}, DepthFields, expansions.data(),
                               nullptr);
        connection.fromChebyshev({device_in.data(), Modes, 1}, {transposed.data(), Modes, 1},
                                 sre::legendre::wholeChunk(DepthFields), expansions.data(), nullptr);
        const std::vector<double> chebyshev = forward.download(), legendre = transposed.download();
        std::vector<int> spots = {0,           1,         2,        3, 126, 127, 128, 129, Modes / 2, Modes / 2 + 1,
                                  Modes - 300, Modes - 2, Modes - 1};
        std::uniform_int_distribution<int> anywhere(0, Modes - 1);
        for (int n = 0; n < RandomSpots; ++n) spots.push_back(anywhere(generator));
        const double *a = in.data() + static_cast<std::size_t>(DepthFields - 1) * Modes;
        const std::size_t field = static_cast<std::size_t>(DepthFields - 1) * Modes;
        const auto scale = [](int k) { return (k % 2 ? -1 : 1) * std::sqrt(Real(2 * k + 1)); };
        Real forward_error = 0, forward_norm = 0, transposed_error = 0, transposed_norm = 0;
        for (int spot : spots)
        {
            Real sum = 0;
            for (int k = spot; k < Modes; k += 2)
                sum += lambda[(k - spot) / 2] * lambda[(k + spot) / 2] * scale(k) * a[k];
            sum *= (spot == 0 ? 1 : 2) / kPi;
            forward_error += (chebyshev[field + spot] - sum) * (chebyshev[field + spot] - sum);
            forward_norm += sum * sum;
            sum = 0;
            for (int n = spot % 2; n <= spot; n += 2)
                sum += (n == 0 ? 1 : 2) / kPi * lambda[(spot - n) / 2] * lambda[(spot + n) / 2] * a[n];
            sum *= scale(spot);
            transposed_error += (legendre[field + spot] - sum) * (legendre[field + spot] - sum);
            transposed_norm += sum * sum;
        }
        const double forward_relative = static_cast<double>(std::sqrt(forward_error / forward_norm)),
                     transposed_relative = static_cast<double>(std::sqrt(transposed_error / transposed_norm));
        std::printf("  2^23 modes, %zu spot outputs: forward %.1e, transposed %.1e\n", spots.size(), forward_relative,
                    transposed_relative);
        EXPECT_LT(forward_relative, kConnectionTolerance);
        EXPECT_LT(transposed_relative, kConnectionTolerance);
    }
} // namespace
