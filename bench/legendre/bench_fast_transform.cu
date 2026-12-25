#include "fast/connection.hpp"
#include "fast/cosine_grid.hpp"
#include "fast/fast_transform.hpp"
#include "fast/node_sampler.hpp"
#include "fast/node_spreader.hpp"
#include "fast/view_projector.hpp"
#include "fast/window.hpp"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

namespace
{
    using Clock = std::chrono::steady_clock;
    constexpr int WarmupRounds = 2;

    double secondsSince(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

    struct Timing
    {
        double least;
        double median;
    };

    // Interleaved rounds expose every operator to the same clock and thermal state, while the minimum filters out
    // transient background interference.
    std::vector<Timing> timed(const std::vector<std::function<void()>> &calls, int repeats)
    {
        cudaEvent_t start, stop;
        SRE_CUDA(cudaEventCreate(&start));
        SRE_CUDA(cudaEventCreate(&stop));
        std::vector<std::vector<float>> times(calls.size());
        for (int round = 0; round < WarmupRounds + repeats; ++round)
            for (std::size_t c = 0; c < calls.size(); ++c)
            {
                SRE_CUDA(cudaEventRecord(start));
                calls[c]();
                SRE_CUDA(cudaEventRecord(stop));
                SRE_CUDA(cudaEventSynchronize(stop));
                float milliseconds = 0;
                SRE_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
                if (round >= WarmupRounds) times[c].push_back(milliseconds);
            }
        std::vector<Timing> result;
        for (auto &t : times)
        {
            std::sort(t.begin(), t.end());
            result.push_back({t.front(), t[t.size() / 2]});
        }
        return result;
    }

    void print(const char *name, Timing t) { std::printf(" %s %.3f (%.3f)", name, t.least, t.median); }

    std::vector<double> randomFields(std::size_t count)
    {
        std::mt19937_64 generator(1);
        std::normal_distribution<double> normal;
        std::vector<double> fields(count);
        for (double &value : fields) value = normal(generator);
        return fields;
    }
} // namespace

int main(int argc, char **argv)
{
    using namespace sre::legendre;
    const int stages = 1 << std::atoi(argv[1]);
    const int view_modes = argc > 2 ? std::atoi(argv[2]) : 2;
    const int repeats = argc > 3 ? std::atoi(argv[3]) : 9;
    SRE_CUDA(cudaFree(nullptr));
    std::printf("s = 2^%s, %d local modes per view; least (median) ms\n", argv[1], view_modes);
    auto start = Clock::now();
    const sre::GaussLegendreRule rule(stages);
    SRE_CUDA(cudaDeviceSynchronize());
    std::printf("  rule setup %.3f ms\n", 1e3 * secondsSince(start));
    const long half_size = cosineGridHalfSize(stages);
    start = Clock::now();
    const FastTransform transform(rule, view_modes);
    SRE_CUDA(cudaDeviceSynchronize());
    constexpr double RuleBytesPerStage = 5 * sizeof(double);
    std::printf("  transform setup %.3f ms, %.1f bytes per stage with the rule\n", 1e3 * secondsSince(start),
                static_cast<double>(transform.get_device_bytes() + transform.get_workspace_bytes()) / stages +
                    RuleBytesPerStage);
    {
        const Connection connection(stages);
        const auto window = deviceWindowTable();
        const CosineGrid grid(stages, half_size);
        const NodeSampler sampler(stages, half_size, rule.get_angle_offsets(), window.data());
        const NodeSpreader spreader(stages, half_size, rule.get_angle_offsets(), rule.get_weights(), window.data());
        const ViewProjector projector(stages, half_size, view_modes, rule.get_angle_offsets(), window.data());
        sre::DeviceBuffer<double> modes(static_cast<std::size_t>(ChunkFields) * stages), back(modes.size()),
            values(modes.size()), local(static_cast<std::size_t>(ChunkFields) * view_modes * (stages + 1));
        sre::DeviceBuffer<double2> fine(static_cast<std::size_t>(ChunkFields) * half_size),
            work_area(grid.get_work_area_size());
        sre::DeviceBuffer<double> expansions(connection.get_expansion_count());
        modes.upload(randomFields(modes.size()));
        const StridedFields<double> coefficients = {&fine.data()->x, 2 * half_size, 2};
        for (int fields : {ChunkFields / 2, ChunkFields})
        {
            const auto t = timed({[&]
                                  {
                                      connection.toChebyshev({modes.data(), stages, 1}, coefficients, fields,
                                                             expansions.data(), nullptr);
                                  },
                                  [&] { grid.toGrid(fine.data(), fields, work_area.data(), nullptr); },
                                  [&] { sampler.sample(fine.data(), values.data(), wholeChunk(fields), nullptr); },
                                  [&] { projector.project(fine.data(), local.data(), wholeChunk(fields), nullptr); },
                                  [&] { spreader.spread(values.data(), fine.data(), fields, nullptr); },
                                  [&] { grid.fromGrid(fine.data(), fields, work_area.data(), nullptr); },
                                  [&]
                                  {
                                      connection.fromChebyshev(
                                          {coefficients.data, coefficients.pitch, coefficients.stride},
                                          {back.data(), stages, 1}, wholeChunk(fields), expansions.data(), nullptr);
                                  }},
                                 repeats);
            std::printf("  stages, %d fields:", fields);
            const char *names[] = {"connection", "| grid",   "| nodes",       "| views",
                                   "|| spread",  "| grid^T", "| connection^T"};
            for (std::size_t n = 0; n < t.size(); ++n) print(names[n], t[n]);
            std::printf("\n");
        }
    }
    sre::DeviceBuffer<char> workspace(transform.get_workspace_bytes());
    for (int fields : {ChunkFields / 2, ChunkFields})
    {
        const std::size_t count = static_cast<std::size_t>(fields) * stages;
        sre::DeviceBuffer<double> in(count), out(count), back(count),
            local(static_cast<std::size_t>(fields) * view_modes * (stages + 1));
        in.upload(randomFields(count));
        const auto t =
            timed({[&] { transform.synthesize(in.data(), out.data(), {fields}, workspace.data(), nullptr); },
                   [&] { transform.analyze(out.data(), back.data(), {fields}, workspace.data(), nullptr); },
                   [&] { transform.projectViews(in.data(), local.data(), {fields}, workspace.data(), nullptr); }},
                  repeats);
        std::printf("  whole, %d fields:", fields);
        print("synthesize", t[0]);
        print("| analyze", t[1]);
        print("| projectViews", t[2]);
        std::printf("\n");
    }
    return 0;
}
