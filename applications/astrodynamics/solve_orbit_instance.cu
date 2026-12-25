#include "cold_start.hpp"
#include "orbit_instances.hpp"
#include "orbit_transfer.cuh"

#include "sre/chain/chain_steps.cuh"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/runtime/batch_storage.hpp"
#include "sre/sqp/newton_sqp.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

using namespace sre;
using astrodynamics::OrbitTransfer;

namespace
{
    // Beyond 2^16 stages the lattice converges in at most two Krylov steps per SQP subproblem, so a four-vector
    // restart cycle keeps Krylov basis storage small.
    int cycleLength(int s)
    {
        constexpr int kLongCycle = 50, kShortCycle = 4;
        constexpr int kLongCycleLimit = 1 << 16;
        return s <= kLongCycleLimit ? kLongCycle : kShortCycle;
    }

    double usedGiB()
    {
        std::size_t free_bytes, total_bytes;
        SRE_CUDA(cudaMemGetInfo(&free_bytes, &total_bytes));
        return double(total_bytes - free_bytes) / (1 << 30);
    }

    constexpr int kRho = ORBIT_RHO, kDepth = ORBIT_DEPTH, kLatticeBits = ORBIT_LATTICE_BITS;
    using LatticeReal = std::conditional_t<kLatticeBits == 48, DoubleFloat, double>;

    int solve(int argc, char **argv)
    {
        const int argument = std::atoi(argv[1]);
        const int s = argument >= 100 ? argument : 1 << argument;
        const double krylov_tolerance = argc > 3 ? std::atof(argv[3]) : 1e-7;

        const double memory_before = usedGiB();
        const auto setup_start = std::chrono::steady_clock::now();
        const GaussLegendreRule rule(s);
        const auto transform = makeLegendreTransform(rule, kRho);
        const NodeGeometry geometry{s, rule.get_nodes(), rule.get_complements(), rule.get_weights(),
                                    rule.get_view_widths()};
        const OrbitTransfer::Data data = OrbitTransfer::benchmark();
        SqpSettings settings;
        settings.krylov_tolerance = krylov_tolerance;
        settings.krylov_max_iterations = argc > 4 ? std::atoi(argv[4]) : 3000;
        settings.krylov_cycle_length = cycleLength(s);
        NewtonSqp<OrbitTransfer, kRho, kDepth, ResolventStep, LatticeReal, double, false> sqp(geometry, *transform, 1,
                                                                                              settings, data);
        std::vector<double> nodes(s);
        SRE_CUDA(cudaMemcpy(nodes.data(), rule.get_nodes(), s * sizeof(double), cudaMemcpyDeviceToHost));
        const astrodynamics::ColdStart start = astrodynamics::coldStart(data, nodes);
        const SqpArrays<4, 1, double> &st = sqp.get_storage();
        upload(st.initial_states.data, start.initial_state);
        upload(st.rates.data, start.rates);
        upload(st.controls.data, start.controls);
        upload(st.horizons, std::vector<double>{data.horizon});
        cudaStream_t stream;
        SRE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        // One untimed run captures the SQP solver into a CUDA graph and loads all device kernels before timing begins.
        sqp.run(stream);
        SRE_CUDA(cudaStreamSynchronize(stream));
        const double first_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - setup_start).count();

        upload(st.rates.data, start.rates);
        upload(st.controls.data, start.controls);
        for (double *costates : {st.costates.data, st.costate_rates.data})
            upload(costates, std::vector<double>(4 * s, 0.0));
        upload(st.terminal_costates.data, std::vector<double>(4, 0.0));
        SRE_CUDA(cudaDeviceSynchronize());
        const auto solve_start = std::chrono::steady_clock::now();
        sqp.run(stream);
        SRE_CUDA(cudaStreamSynchronize(stream));
        const double solve_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - solve_start).count();

        const int iterations = sqp.downloadIterations()[0];
        const std::vector<double> history = sqp.downloadHistory();
        int min_krylov = 1 << 30, max_krylov = 0;
        for (int it = 0; it <= iterations; ++it)
        {
            const double *row = history.data() + it * HistoryWidth;
            std::printf(
                "  SQP %2d: J %.12e  C %.3e  G %.3e  Krylov %4.0f  alpha %.4f  morse %g shift %.2e restoring %g\n", it,
                row[kHistoryObjective], row[kHistoryDefect], row[kHistoryStationarity], row[kHistoryKrylov],
                row[kHistoryStep], row[kHistoryMorse], row[kHistoryShift], row[kHistoryRestoring]);
            if (row[kHistoryStep] > 0)
            {
                min_krylov = std::min(min_krylov, int(row[kHistoryKrylov]));
                max_krylov = std::max(max_krylov, int(row[kHistoryKrylov]));
            }
        }
        const double *last = history.data() + iterations * HistoryWidth;
        std::printf("lattice %s, ", std::is_same_v<LatticeReal, double> ? "FP64" : "double-float");
        std::printf("s = %d (2^%.2f), s_j = %d, rho = %d: %d SQP steps, Krylov %d-%d, J* = %.12e, C %.2e, G %.2e\n", s,
                    std::log2(double(s)), kDepth, kRho, iterations, min_krylov, max_krylov, last[kHistoryObjective],
                    last[kHistoryDefect], last[kHistoryStationarity]);
        std::printf("solve %.3f s (setup and first run %.3f s), GPU memory %.2f GiB\n", solve_seconds, first_seconds,
                    usedGiB() - memory_before);
        return 0;
    }

    const bool kRegistered = (astrodynamics::instances().push_back({kRho, kDepth, kLatticeBits, &solve}), true);
} // namespace
