#include "sre/legendre/legendre_transform.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

namespace
{
    using Clock = std::chrono::steady_clock;
    constexpr int CallsPerGraph = 33;
    constexpr int Replays = 200, WarmupReplays = 20;

    double secondsSince(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

    double replayMicroseconds(const std::function<void(cudaStream_t)> &call, int calls, cudaStream_t stream)
    {
        cudaGraph_t graph;
        SRE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int n = 0; n < calls; ++n) call(stream);
        SRE_CUDA(cudaStreamEndCapture(stream, &graph));
        cudaGraphExec_t executable;
        SRE_CUDA(cudaGraphInstantiate(&executable, graph, 0));
        std::vector<double> times;
        for (int replay = 0; replay < WarmupReplays + Replays; ++replay)
        {
            const auto start = Clock::now();
            SRE_CUDA(cudaGraphLaunch(executable, stream));
            SRE_CUDA(cudaStreamSynchronize(stream));
            if (replay >= WarmupReplays) times.push_back(1e6 * secondsSince(start));
        }
        SRE_CUDA(cudaGraphExecDestroy(executable));
        SRE_CUDA(cudaGraphDestroy(graph));
        std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
        return times[times.size() / 2];
    }

    // Differencing 33-call and 1-call captured graphs isolates per-call kernel time from graph launch and stream
    // synchronization overhead.
    double perCall(const std::function<void(cudaStream_t)> &call, cudaStream_t stream)
    {
        return (replayMicroseconds(call, CallsPerGraph, stream) - replayMicroseconds(call, 1, stream)) /
               (CallsPerGraph - 1);
    }
} // namespace

template <class Real>
void benchmark(const char *name, const sre::GaussLegendreRule &rule, int view_modes, int fields, cudaStream_t stream)
{
    const int stages = rule.get_stage_count();
    const auto transform = sre::makeLegendreTransform<Real>(rule, view_modes);
    const std::size_t count = static_cast<std::size_t>(fields) * stages;
    std::vector<double> modes(count);
    for (std::size_t e = 0; e < count; ++e) modes[e] = std::cos(0.7 * double(e)) / (1.0 + double(e % stages));
    sre::DeviceBuffer<double> in(count), out(count), back(count),
        local(static_cast<std::size_t>(fields) * view_modes * (stages + 1));
    in.upload(modes);
    const double synthesize =
        perCall([&](cudaStream_t s) { transform->synthesize(in.data(), out.data(), {fields}, nullptr, s); }, stream);
    const double analyze =
        perCall([&](cudaStream_t s) { transform->analyze(out.data(), back.data(), {fields}, nullptr, s); }, stream);
    const double project = perCall([&](cudaStream_t s)
                                   { transform->projectViews(in.data(), local.data(), {fields}, nullptr, s); }, stream);
    const std::vector<double> round_trip = back.download();
    double error = 0, norm = 0;
    for (std::size_t e = 0; e < count; ++e)
        error += (round_trip[e] - modes[e]) * (round_trip[e] - modes[e]), norm += modes[e] * modes[e];
    std::printf("  %-12s synthesize %8.2f us, analyze %8.2f us, projectViews %8.2f us; round trip %.1e\n", name,
                synthesize, analyze, project, std::sqrt(error / norm));
}

int main(int argc, char **argv)
{
    const int stages = argc > 1 ? std::atoi(argv[1]) : 240;
    const int view_modes = argc > 2 ? std::atoi(argv[2]) : 3;
    const int fields = argc > 3 ? std::atoi(argv[3]) : 28;
    SRE_CUDA(cudaFree(nullptr));
    cudaStream_t stream;
    SRE_CUDA(cudaStreamCreate(&stream));
    auto start = Clock::now();
    const sre::GaussLegendreRule rule(stages);
    const double rule_seconds = secondsSince(start);
    start = Clock::now();
    const auto transform = sre::makeLegendreTransform(rule, view_modes);
    const double transform_seconds = secondsSince(start);
    std::printf("s = %d, %d local modes per view, %d fields: rule setup %.3f ms, transform setup %.3f ms\n", stages,
                view_modes, fields, 1e3 * rule_seconds, 1e3 * transform_seconds);
    // Lighter precisions run before FP64 so sustained double-precision load does not throttle boost clocks early.
    benchmark<float>("FP32", rule, view_modes, fields, stream);
    benchmark<sre::DoubleFloat>("double-float", rule, view_modes, fields, stream);
    benchmark<double>("FP64", rule, view_modes, fields, stream);
    SRE_CUDA(cudaStreamDestroy(stream));
    return 0;
}
