#include "pendulum.cuh"

#include "sre/chain/chain_steps.cuh"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/legendre/legendre_transform.hpp"
#include "sre/sqp/newton_sqp.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <string>
#include <vector>

namespace
{
    using sre::bench::Pendulum;
    constexpr int kDepth = 2;
    template <class Step>
    using Sqp = sre::NewtonSqp<Pendulum, 2, kDepth, Step, float>;

    constexpr double kHorizon = 5.0;
    constexpr double kDamping = 0.15;
    constexpr double kDiscount = 0.05;
    // Global swing-up uses a 1e-6 Krylov tolerance, whereas converging runs use 1e-10 so asymptotic Newton steps keep
    // unit step length.
    constexpr double kSearchKrylovTolerance = 1e-6;
    constexpr double kTightKrylovTolerance = 1e-10;
    constexpr double kTolerance = 1e-8;
    constexpr int kMaxBacktracks = 4;
    constexpr int kTimedRuns = 5;

    // The three seed regimes test nonconvex swing-up, local upright regulation, and warp divergence when batch entry 0
    // swings up inside a regulating batch.
    enum class Seeds
    {
        kSwingUp,
        kRegulate,
        kOutlier
    };

    struct Seed
    {
        std::vector<double> initial_states, controls;
    };

    constexpr double kSwingAngleStep = 0.01;
    constexpr int kSwingAngleCycle = 7;
    constexpr double kSwingTorque = 0.3;
    constexpr double kSwingFrequency = 6.0;
    constexpr int kSwingFrequencyCycle = 5;
    constexpr double kRegulateAngle = 0.3;
    constexpr double kRegulateAngleStep = 0.05;
    constexpr int kRegulateAngleCycle = 5;
    constexpr double kRegulateSpeedStep = 0.1;
    constexpr int kRegulateSpeedCycle = 3;

    Seed seeds(Seeds kind, int batch, const std::vector<double> &nodes)
    {
        Seed seed;
        for (int b = 0; b < batch; ++b)
        {
            if (kind == Seeds::kSwingUp || (kind == Seeds::kOutlier && b == 0))
            {
                seed.initial_states.push_back(std::numbers::pi + kSwingAngleStep * (b % kSwingAngleCycle));
                seed.initial_states.push_back(0.0);
                const double frequency = kSwingFrequency * (1 + b % kSwingFrequencyCycle);
                for (double c : nodes) seed.controls.push_back(kSwingTorque * std::sin(frequency * c + b));
            }
            else
            {
                seed.initial_states.push_back(kRegulateAngle + kRegulateAngleStep * (b % kRegulateAngleCycle));
                seed.initial_states.push_back(kRegulateSpeedStep * (b % kRegulateSpeedCycle));
                seed.controls.insert(seed.controls.end(), nodes.size(), 0.0);
            }
        }
        return seed;
    }

    template <class S>
    void load(S &sqp, const Seed &seed)
    {
        const sre::SqpArrays<2, 1, double> &st = sqp.get_storage();
        sre::upload(st.initial_states.data, seed.initial_states);
        sre::upload(st.controls.data, seed.controls);
        const std::vector<double> nodal(2 * seed.controls.size(), 0.0), terminal(seed.initial_states.size(), 0.0);
        for (double *zeroed : {st.rates.data, st.costates.data, st.costate_rates.data}) sre::upload(zeroed, nodal);
        sre::upload(st.terminal_costates.data, terminal);
    }

    template <class S>
    double medianMilliseconds(S &sqp, const Seed &seed, cudaStream_t stream)
    {
        std::vector<double> times;
        for (int run = 0; run <= kTimedRuns; ++run)
        {
            load(sqp, seed);
            SRE_CUDA(cudaDeviceSynchronize());
            const auto start = std::chrono::steady_clock::now();
            sqp.run(stream);
            SRE_CUDA(cudaStreamSynchronize(stream));
            if (run > 0)
                times.push_back(
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
        std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
        return times[times.size() / 2];
    }

    template <class S>
    void report(const char *name, const char *form, int batch, double milliseconds, const S &sqp,
                const sre::SqpSettings &settings)
    {
        const std::vector<double> history = sqp.downloadHistory();
        const std::vector<int> iterations = sqp.downloadIterations();
        const int rows = sre::historyRows(settings.max_iterations);
        int steps = 0, backtracked = 0, krylov_max = 0, statuses[4] = {};
        double krylov = 0;
        for (int b = 0; b < batch; ++b)
        {
            const double *row = history.data() + std::size_t(b) * rows * sre::HistoryWidth;
            for (int k = 0; k < iterations[b]; ++k, row += sre::HistoryWidth)
            {
                krylov += row[sre::kHistoryKrylov];
                krylov_max = std::max(krylov_max, int(row[sre::kHistoryKrylov]));
                backtracked += row[sre::kHistoryStep] < 1.0;
            }
            steps += iterations[b];
            ++statuses[int(row[sre::kHistoryStatus])];
        }
        const int longest = *std::max_element(iterations.begin(), iterations.end());
        std::printf("%-9s %-14s batch %5d  %8.3f ms  %2d steps  %7.3f ms/step  Krylov %4.1f (max %2d)  "
                    "backtracked %5.1f%%  converged/capped/diverged %d/%d/%d\n",
                    name, form, batch, milliseconds, longest, milliseconds / longest, krylov / steps, krylov_max,
                    100.0 * backtracked / steps, statuses[sre::kSqpConverged], statuses[sre::kSqpCapped],
                    statuses[sre::kSqpDiverged]);
    }
} // namespace

int main(int argc, char **argv)
{
    const int stages = argc > 1 ? std::atoi(argv[1]) : 256;
    const int steps = argc > 2 ? std::atoi(argv[2]) : 10;
    const std::string arithmetic = argc > 3 ? argv[3] : "double";
    std::vector<int> batches;
    for (int a = 4; a < argc; ++a) batches.push_back(std::atoi(argv[a]));
    if (batches.empty()) batches = {2, 32, 256, 1024, 4096};

    const sre::GaussLegendreRule rule(stages);
    const auto transform = arithmetic == "float"          ? sre::makeLegendreTransform<float>(rule, 2)
                           : arithmetic == "double-float" ? sre::makeLegendreTransform<sre::DoubleFloat>(rule, 2)
                                                          : sre::makeLegendreTransform<double>(rule, 2);
    std::printf("s = %d, transforms in %s\n", stages, arithmetic.c_str());
    std::vector<double> nodes(stages);
    SRE_CUDA(cudaMemcpy(nodes.data(), rule.get_nodes(), stages * sizeof(double), cudaMemcpyDeviceToHost));
    const sre::NodeGeometry geometry{stages, rule.get_nodes(), rule.get_complements(), rule.get_weights(),
                                     rule.get_view_widths()};
    const Pendulum::Data data{kDamping, kDiscount, kHorizon, rule.get_nodes()};
    cudaStream_t stream;
    SRE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const struct
    {
        const char *name;
        Seeds kind;
    } sets[] = {{"swing-up", Seeds::kSwingUp}, {"regulate", Seeds::kRegulate}, {"outlier", Seeds::kOutlier}};
    const auto run = [&]<class Step>(const char *form, const auto &set, int batch)
    {
        sre::SqpSettings settings;
        settings.max_iterations = steps;
        if (set.kind == Seeds::kSwingUp)
        {
            settings.krylov_tolerance = kSearchKrylovTolerance;
            settings.min_iterations = steps;
        }
        else
        {
            settings.krylov_tolerance = kTightKrylovTolerance;
            settings.defect_tolerance = settings.stationarity_tolerance = kTolerance;
            settings.max_backtracks = kMaxBacktracks;
        }
        Sqp<Step> sqp(geometry, *transform, batch, settings, data);
        sre::upload(sqp.get_storage().horizons, std::vector<double>(batch, kHorizon));
        const double milliseconds = medianMilliseconds(sqp, seeds(set.kind, batch, nodes), stream);
        report(set.name, form, batch, milliseconds, sqp, settings);
    };
    for (const auto &set : sets)
        for (int batch : batches)
        {
            run.template operator()<sre::ResolventStep>("resolvent", set, batch);
            run.template operator()<sre::RiccatiKalmanStep>("riccati-kalman", set, batch);
        }
    SRE_CUDA(cudaStreamDestroy(stream));
    return 0;
}
