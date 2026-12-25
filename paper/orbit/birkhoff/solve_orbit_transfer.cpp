// This driver runs the global Chebyshev Birkhoff baseline [19] on the 775.6-revolution orbital transfer of
// Section VIII-A.
#include "sqp/composite_step_sqp.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

using namespace birkhoff;

namespace
{
    double secondsSince(std::chrono::steady_clock::time_point start)
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    double gibibytes(std::size_t bytes) { return double(bytes) / (1024.0 * 1024.0 * 1024.0); }

    const char *name(CompositeStepStatus status)
    {
        switch (status)
        {
        case CompositeStepStatus::Converged:
            return "converged";
        case CompositeStepStatus::StepTolerance:
            return "step_tolerance";
        case CompositeStepStatus::MaxIterations:
            return "max_iterations";
        }
        return "unknown";
    }
} // namespace

int main(int argc, char **argv)
{
    if (argc != 2 && argc != 3)
    {
        std::fprintf(stderr, "usage: %s <exponent> [history.csv]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int exponent = std::atoi(argv[1]), degree = 1 << exponent;

    const auto setup_start = std::chrono::steady_clock::now();
    BirkhoffOperator op(degree);
    OrbitTransfer transfer(op, kBenchmarkThrustAcceleration, kBenchmarkFinalTime);
    AugmentedSolver solver(op, transfer.get_spaces());
    Vector x = transfer.coldStart();
    Vector l(transfer.get_layout().dualSize());
    setZero(l);
    CompositeStepSqp sqp(transfer, solver, {}, stdout);
    const double setup_seconds = secondsSince(setup_start);
    std::printf("Bolza orbit transfer, T = %.1f, a = %.3e, N = 2^%d (%d nodes), J0 = %.10e\n", kBenchmarkFinalTime,
                kBenchmarkThrustAcceleration, exponent, degree + 1, transfer.get_objective().value(x));
    std::fflush(stdout);

    const auto solve_start = std::chrono::steady_clock::now();
    const CompositeStepStatus status = sqp.run(x, l);
    const double solve_seconds = secondsSince(solve_start);

    const OrbitObjective &objective = transfer.get_objective();
    const KrylovStatistics &kkt = solver.get_statistics(), &state = solver.get_state_statistics();
    std::printf("status %s: SQP iterations %d, KKT (augmented) solves %ld with %ld GMRES iterations\n", name(status),
                sqp.get_history().back().iteration, kkt.calls, kkt.iterations);
    std::printf("FastLinSol calls %ld, iterations %ld (%.1f per call), unconverged %ld\n", state.calls,
                state.iterations, double(state.iterations) / double(state.calls), state.unconverged);
    std::printf("J* = %.10e (Phi %.10e, running %.10e)   time: setup %.3f s, solve %.3f s (augmented solves %.3f s, "
                "FastLinSol %.3f s)\n",
                objective.value(x), objective.terminalCost(x), objective.runningCost(x), setup_seconds, solve_seconds,
                kkt.seconds, state.seconds);
    const DeviceMemory &memory = solver.get_memory();
    std::printf("device memory in use %.3f GiB at its peak, %.3f GiB before the solver\n",
                gibibytes(memory.get_peak_bytes()), gibibytes(memory.get_initial_bytes()));
    if (argc == 3) writeCsv(argv[2], sqp.get_history());
    return status == CompositeStepStatus::Converged ? EXIT_SUCCESS : EXIT_FAILURE;
}
