#include "fast/cosine_grid.hpp"
#include "fast/node_sampler.hpp"
#include "fast/node_spreader.hpp"
#include "fast/window.hpp"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/device_buffer.hpp"
#include "support/legendre_oracle.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>

namespace
{
    using sre::test::Real;

    constexpr double kTransformTolerance = 2e-14;
    constexpr int Fields = 5;
    constexpr int SpotNodes = 48;

    std::vector<double> download(const double *device, std::size_t count)
    {
        std::vector<double> host(count);
        SRE_CUDA(cudaMemcpy(host.data(), device, count * sizeof(double), cudaMemcpyDeviceToHost));
        return host;
    }

    std::vector<double2> onGrid(const std::vector<double> &coefficients, int stages, long half_size)
    {
        const double unset = std::numeric_limits<double>::quiet_NaN();
        std::vector<double2> grid(coefficients.size() / stages * half_size, double2{unset, unset});
        for (std::size_t at = 0; at < coefficients.size(); ++at)
            grid[at / stages * half_size + at % stages].x = coefficients[at];
        return grid;
    }
    std::vector<double> fromGrid(const std::vector<double2> &grid, int stages, long half_size)
    {
        std::vector<double> coefficients(grid.size() / half_size * stages);
        for (std::size_t at = 0; at < coefficients.size(); ++at)
            coefficients[at] = grid[at / stages * half_size + at % stages].x;
        return coefficients;
    }

    // Reducing the rational base phase modulo 8s + 4 in integer arithmetic before adding the angle offset preserves
    // phase accuracy at large s.
    Real cosineSeriesAtNode(const double *coefficients, int stages, long j, double angle_offset)
    {
        const long period = 8L * stages + 4;
        Real sum = 0;
        for (long n = 0; n < stages; ++n)
            sum +=
                coefficients[n] * std::cos(2 * sre::test::kPi * static_cast<Real>((n * (4 * j + 3)) % period) / period +
                                           n * static_cast<Real>(angle_offset));
        return sum;
    }

    class CosineGridTest : public ::testing::TestWithParam<int>
    {
    };

    TEST_P(CosineGridTest, NodeValuesMatchLongDoubleSums)
    {
        const int stages = GetParam();
        const sre::GaussLegendreRule rule(stages);
        const long half_size = sre::legendre::cosineGridHalfSize(stages);
        const sre::legendre::CosineGrid grid(stages, half_size);
        const sre::DeviceBuffer<double> window = sre::legendre::deviceWindowTable();
        const sre::legendre::NodeSampler sampler(stages, half_size, rule.get_angle_offsets(), window.data());
        std::mt19937_64 generator(4);
        std::normal_distribution<double> normal;
        std::vector<double> coefficients(static_cast<std::size_t>(Fields) * stages);
        for (double &value : coefficients) value = normal(generator);
        sre::DeviceBuffer<double> values(coefficients.size());
        sre::DeviceBuffer<double2> fine(static_cast<std::size_t>(Fields) * half_size),
            work_area(grid.get_work_area_size());
        fine.upload(onGrid(coefficients, stages, half_size));
        grid.toGrid(fine.data(), Fields, work_area.data(), nullptr);
        sampler.sample(fine.data(), values.data(), sre::legendre::wholeChunk(Fields), nullptr);
        const std::vector<double> computed = values.download();
        const std::vector<double> offsets = download(rule.get_angle_offsets(), stages);
        std::uniform_int_distribution<long> anywhere(0, stages - 1);
        const double rms = std::sqrt(0.5 * stages);
        for (int spot = 0; spot < SpotNodes; ++spot)
        {
            const long j = spot < 12 ? spot : (spot < 24 ? stages - 1 - (spot - 12) : anywhere(generator));
            for (int f : {0, Fields - 1})
            {
                const Real reference = cosineSeriesAtNode(coefficients.data() + static_cast<std::size_t>(f) * stages,
                                                          stages, j, offsets[j]);
                EXPECT_NEAR(computed[static_cast<std::size_t>(f) * stages + j], static_cast<double>(reference),
                            kTransformTolerance * rms)
                    << "node " << j << ", field " << f;
            }
        }
    }

    TEST_P(CosineGridTest, SpreadingIsTheTransposeOfSampling)
    {
        const int stages = GetParam();
        const sre::GaussLegendreRule rule(stages);
        const long half_size = sre::legendre::cosineGridHalfSize(stages);
        const sre::legendre::CosineGrid grid(stages, half_size);
        const sre::DeviceBuffer<double> window = sre::legendre::deviceWindowTable();
        const sre::legendre::NodeSampler sampler(stages, half_size, rule.get_angle_offsets(), window.data());
        const sre::legendre::NodeSpreader spreader(stages, half_size, rule.get_angle_offsets(), rule.get_weights(),
                                                   window.data());
        std::mt19937_64 generator(8);
        std::normal_distribution<double> normal;
        std::vector<double> x(static_cast<std::size_t>(Fields) * stages), y(x.size());
        for (double &value : x) value = normal(generator);
        for (double &value : y) value = normal(generator);
        sre::DeviceBuffer<double> device_y(y.size()), sampled(x.size());
        sre::DeviceBuffer<double2> fine(static_cast<std::size_t>(Fields) * half_size),
            work_area(grid.get_work_area_size());
        fine.upload(onGrid(x, stages, half_size));
        device_y.upload(y);
        grid.toGrid(fine.data(), Fields, work_area.data(), nullptr);
        sampler.sample(fine.data(), sampled.data(), sre::legendre::wholeChunk(Fields), nullptr);
        spreader.spread(device_y.data(), fine.data(), Fields, nullptr);
        grid.fromGrid(fine.data(), Fields, work_area.data(), nullptr);
        const std::vector<double> sgx = sampled.download(), gsy = fromGrid(fine.download(), stages, half_size);
        const std::vector<double> weights = download(rule.get_weights(), stages);
        for (int f = 0; f < Fields; ++f)
        {
            Real left = 0, right = 0, scale = 0;
            for (int n = 0; n < stages; ++n)
            {
                const std::size_t at = static_cast<std::size_t>(f) * stages + n;
                left += static_cast<Real>(weights[n]) * sgx[at] * y[at];
                right += static_cast<Real>(x[at]) * gsy[at];
                scale += std::fabs(x[at] * gsy[at]);
            }
            EXPECT_LT(static_cast<double>(std::fabs(left - right) / scale), kTransformTolerance) << "field " << f;
        }
    }

    INSTANTIATE_TEST_SUITE_P(Stages, CosineGridTest, ::testing::Values(4096, 5001, 1 << 17));

    TEST(CosineGridSize, IsTheNextFiveSmoothInteger)
    {
        EXPECT_EQ(sre::legendre::cosineGridHalfSize(4096), 4096);
        EXPECT_EQ(sre::legendre::cosineGridHalfSize(5001), 5120);
        EXPECT_EQ(sre::legendre::cosineGridHalfSize(1000001), 1012500);
    }
} // namespace
