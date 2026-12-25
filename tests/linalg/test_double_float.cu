#include "sre/linalg/double_float_math.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cfloat>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr double kRelativeTolerance = 0x1p-44;
        constexpr int kSamples = 1 << 16;

        enum class Function
        {
            kSqrt,
            kExp,
            kExpm1,
            kLog1p,
            kSin,
            kCos,
            kAtan2
        };

        __global__ void evaluateKernel(Function function, int count, const double *x, const double *y, double *out)
        {
            const int t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= count) return;
            const DoubleFloat a(x[t]), b(y[t]);
            DoubleFloat value;
            switch (function)
            {
            case Function::kSqrt:
                value = sqrt(a);
                break;
            case Function::kExp:
                value = exp(a);
                break;
            case Function::kExpm1:
                value = expm1(a);
                break;
            case Function::kLog1p:
                value = log1p(a);
                break;
            case Function::kSin:
                value = sin(a);
                break;
            case Function::kCos:
                value = cos(a);
                break;
            case Function::kAtan2:
                value = atan2(a, b);
                break;
            }
            out[t] = double(value);
        }

        template <class Reference, class Scale>
        double worstError(Function function, const std::vector<double> &x, const std::vector<double> &y,
                          Reference reference, Scale scale)
        {
            DeviceBuffer<double> dx(x.size()), dy(y.size()), out(x.size());
            dx.upload(x);
            dy.upload(y);
            evaluateKernel<<<(kSamples + 127) / 128, 128>>>(function, kSamples, dx.data(), dy.data(), out.data());
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const std::vector<double> values = out.download();
            double worst = 0;
            for (int t = 0; t < kSamples; ++t)
            {
                const double a = double(DoubleFloat(x[t])), b = double(DoubleFloat(y[t]));
                const double expected = reference(a, b);
                worst = std::fmax(worst, std::fabs(values[t] - expected) / scale(expected, a));
            }
            return worst;
        }

        std::vector<double> uniform(double low, double high, unsigned seed)
        {
            std::mt19937 generator(seed);
            std::uniform_real_distribution<double> distribution(low, high);
            std::vector<double> v(kSamples);
            for (double &e : v) e = distribution(generator);
            return v;
        }

        double magnitude(double v, double) { return std::fabs(v); }
        double conditioned(double v, double a) { return std::fabs(v) * std::fmax(1.0, std::fabs(a)); }
        double resolution(double, double a) { return std::fmax(1.0, std::fabs(a)); }
        double unit(double, double) { return 1.0; }

        std::vector<double> conversionInputs()
        {
            std::mt19937_64 generator(11);
            std::vector<double> x;
            for (int t = 0; t < kSamples; ++t)
            {
                const unsigned long long bits = generator();
                x.push_back(std::bit_cast<double>(bits));
                const float f = std::bit_cast<float>(unsigned(bits >> 32) & 0x7f7fffffu);
                x.push_back(double(f) + 0.5 * (double(std::nextafter(f, 2 * f)) - double(f)));
            }
            const double limits = std::numeric_limits<double>::max(),
                         infinity = std::numeric_limits<double>::infinity();
            for (double special :
                 {0.0, -0.0, 0x1p-74, 0x1p-75, 0x1p-126, 0x1p-149, 0x1p127, 0x1p128, limits, infinity, -infinity,
                  std::numeric_limits<double>::quiet_NaN(), 4.9e-324, double(FLT_MAX), double(FLT_MAX) * (1 + 0x1p-30)})
                x.push_back(special);
            return x;
        }

        __global__ void splitKernel(int count, const double *x, float *parts, double *back)
        {
            const int t = blockIdx.x * blockDim.x + threadIdx.x;
            if (t >= count) return;
            const DoubleFloat pair(x[t]);
            parts[2 * t] = pair.hi;
            parts[2 * t + 1] = pair.lo;
            back[t] = double(pair);
        }

        bool sameBits(float a, float b)
        {
            return std::isnan(a) ? std::isnan(b) : std::bit_cast<unsigned>(a) == std::bit_cast<unsigned>(b);
        }
        bool sameBits(double a, double b)
        {
            return std::isnan(a) ? std::isnan(b)
                                 : std::bit_cast<unsigned long long>(a) == std::bit_cast<unsigned long long>(b);
        }

        TEST(DoubleFloatConversion, MatchesTheConversions)
        {
            const std::vector<double> x = conversionInputs();
            const int count = int(x.size());
            DeviceBuffer<double> dx(x.size()), back(x.size());
            DeviceBuffer<float> parts(2 * x.size());
            dx.upload(x);
            splitKernel<<<(count + 127) / 128, 128>>>(count, dx.data(), parts.data(), back.data());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const std::vector<float> device = parts.download();
            const std::vector<double> device_back = back.download();
            int mismatches = 0;
            for (int t = 0; t < count; ++t)
            {
                const float hi = float(x[t]), lo = float(x[t] - double(hi));
                const double widened = double(hi) + double(lo);
                const DoubleFloat host(x[t]);
                mismatches += !sameBits(host.hi, hi) || !sameBits(host.lo, lo) || !sameBits(double(host), widened) ||
                              !sameBits(device[2 * t], hi) || !sameBits(device[2 * t + 1], lo) ||
                              !sameBits(device_back[t], widened);
            }
            EXPECT_EQ(mismatches, 0);
        }

        TEST(DoubleFloatMath, SqrtOverMagnitudes)
        {
            std::vector<double> x = uniform(-60, 60, 1);
            for (double &e : x) e = std::exp2(e);
            EXPECT_LT(worstError(
                          Function::kSqrt, x, x, [](double a, double) { return std::sqrt(a); }, magnitude),
                      kRelativeTolerance);
        }

        // Restricting x >= -70 keeps the low float of exp above the FP32 subnormal floor 2^-126.
        TEST(DoubleFloatMath, ExpOverTheNormalRange)
        {
            const std::vector<double> x = uniform(-70, 86, 2);
            EXPECT_LT(worstError(
                          Function::kExp, x, x, [](double a, double) { return std::exp(a); }, conditioned),
                      kRelativeTolerance);
        }

        TEST(DoubleFloatMath, Expm1NearZeroAndBeyond)
        {
            std::vector<double> x = uniform(-30, 30, 8), tiny = uniform(-40, -1, 9);
            for (int t = 0; t < kSamples / 2; ++t) x[t] = (t % 2 ? -1 : 1) * std::exp2(tiny[t]);
            EXPECT_LT(worstError(
                          Function::kExpm1, x, x, [](double a, double) { return std::expm1(a); }, conditioned),
                      kRelativeTolerance);
        }

        TEST(DoubleFloatMath, Log1pNearZeroAndBeyond)
        {
            std::vector<double> x = uniform(-0.9, 50, 3), tiny = uniform(-40, -1, 4);
            for (int t = 0; t < kSamples / 2; ++t) x[t] = (t % 2 ? -1 : 1) * std::exp2(tiny[t]);
            EXPECT_LT(worstError(
                          Function::kLog1p, x, x, [](double a, double) { return std::log1p(a); }, magnitude),
                      kRelativeTolerance);
        }

        TEST(DoubleFloatMath, SinAndCosOverManyTurns)
        {
            const std::vector<double> x = uniform(-1000, 1000, 5);
            EXPECT_LT(worstError(
                          Function::kSin, x, x, [](double a, double) { return std::sin(a); }, resolution),
                      kRelativeTolerance);
            EXPECT_LT(worstError(
                          Function::kCos, x, x, [](double a, double) { return std::cos(a); }, resolution),
                      kRelativeTolerance);
        }

        TEST(DoubleFloatMath, Atan2AroundTheCircle)
        {
            const std::vector<double> x = uniform(-5, 5, 6), y = uniform(-5, 5, 7);
            EXPECT_LT(worstError(
                          Function::kAtan2, y, x, [](double a, double b) { return std::atan2(a, b); }, unit),
                      kRelativeTolerance);
        }
    } // namespace
} // namespace sre
