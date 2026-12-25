#include "sre/legendre/legendre_transform.hpp"

#include "sre/runtime/cuda_check.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <random>
#include <thread>
#include <vector>

namespace
{
    constexpr int ViewModes = 2, Fields = 3, Rounds = 300;

    class Caller
    {
    public:
        Caller(const sre::LegendreTransform &transform, int stages, unsigned seed)
            : transform_(transform), in_(std::size_t(Fields) * stages), values_(in_.size()), modes_(in_.size()),
              local_(std::size_t(Fields) * ViewModes * (stages + 1)), workspace_(transform.get_workspace_bytes())
        {
            std::mt19937_64 generator(seed);
            std::normal_distribution<double> normal;
            std::vector<double> fields(in_.size());
            for (double &value : fields) value = normal(generator);
            in_.upload(fields);
            SRE_CUDA(cudaStreamCreate(&stream_));
        }
        ~Caller() { cudaStreamDestroy(stream_); }

        std::vector<std::vector<double>> run()
        {
            transform_.synthesize(in_.data(), values_.data(), {Fields}, workspace_.data(), stream_);
            transform_.analyze(in_.data(), modes_.data(), {Fields}, workspace_.data(), stream_);
            transform_.projectViews(in_.data(), local_.data(), {Fields}, workspace_.data(), stream_);
            SRE_CUDA(cudaStreamSynchronize(stream_));
            return {values_.download(), modes_.download(), local_.download()};
        }

    private:
        const sre::LegendreTransform &transform_;
        sre::DeviceBuffer<double> in_, values_, modes_, local_;
        sre::DeviceBuffer<char> workspace_;
        cudaStream_t stream_;
    };

    // At 2,560 stages concurrent threads contend primarily for the host cuFFT plan lock, whereas at 65,536 stages
    // device kernels overlap across streams.
    class TransformSharing : public ::testing::TestWithParam<int>
    {
    };

    TEST_P(TransformSharing, ConcurrentCallersMatchSequentialOnes)
    {
        const sre::GaussLegendreRule rule(GetParam());
        const auto transform = sre::makeLegendreTransform(rule, ViewModes);
        Caller callers[] = {{*transform, GetParam(), 1}, {*transform, GetParam(), 2}};
        const std::vector<std::vector<double>> expected[] = {callers[0].run(), callers[1].run()};
        int wrong[] = {0, 0};
        const auto repeat = [&](int c)
        {
            for (int round = 0; round < Rounds; ++round) wrong[c] += callers[c].run() != expected[c];
        };
        std::thread other(repeat, 1);
        repeat(0);
        other.join();
        EXPECT_EQ(wrong[0], 0);
        EXPECT_EQ(wrong[1], 0);
    }
    INSTANTIATE_TEST_SUITE_P(Paths, TransformSharing, ::testing::Values(2560, 1 << 16));
} // namespace
