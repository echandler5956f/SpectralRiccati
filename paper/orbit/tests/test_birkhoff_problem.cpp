#include "common_problem.hpp"

#include "astrodynamics/cold_start.hpp"
#include "transfer/orbit_transfer.hpp"

#include <gtest/gtest.h>

#include <vector>

namespace orbit_problem
{
    namespace
    {
        constexpr int kDegree = 64;

        struct Benchmark
        {
            birkhoff::BirkhoffOperator op{kDegree};
            birkhoff::OrbitTransfer transfer{op, birkhoff::kBenchmarkThrustAcceleration, birkhoff::kBenchmarkFinalTime};
            birkhoff::Vector x = transfer.coldStart();

            State nodeState(int k) const
            {
                const int nodes = transfer.get_layout().num_nodes;
                return {x[k], x[nodes + k], x[2 * nodes + k], x[3 * nodes + k]};
            }
        };
    } // namespace

    TEST(BirkhoffProblem, HoldsTheCommonDynamicsAndCost)
    {
        Cases cases;
        const birkhoff::OrbitDynamics dynamics{birkhoff::kBenchmarkThrustAcceleration};
        for (int i = 0; i < Cases::kCount; ++i)
        {
            const State x = cases.state();
            const double u = cases.steering();
            State f;
            dynamics.evaluate(x.data(), u, f.data());
            const State expected = rate(x, u);
            for (int c = 0; c < 4; ++c) EXPECT_NEAR(f[c], expected[c], 1e-15);
        }

        Benchmark benchmark;
        const double u = 0.7;
        const auto &layout = benchmark.transfer.get_layout();
        for (int k = 0; k < layout.num_nodes; ++k) benchmark.x[layout.controlOffset() + k] = u;
        const double expected = terminalCost(benchmark.nodeState(layout.num_nodes - 1)) + kHorizon * runningCost(u);
        EXPECT_NEAR(benchmark.transfer.get_objective().value(benchmark.x), expected, 1e-14);
    }

    TEST(BirkhoffProblem, StartsFromTheSameTrajectoryAsSre)
    {
        const Benchmark benchmark;
        const int count = benchmark.transfer.get_layout().num_nodes;
        std::vector<double> nodes(count);
        for (int k = 0; k < count; ++k) nodes[k] = 0.5 * (benchmark.op.get_nodes()[k] + 1.0);
        const auto start = sre::astrodynamics::coldStart(sre::astrodynamics::OrbitTransfer::benchmark(), nodes);
        for (int k = 0; k < count; ++k)
        {
            const State expected = rate(benchmark.nodeState(k), 0.0);
            for (int c = 0; c < 4; ++c) EXPECT_NEAR(start.rates[c * count + k], expected[c], 1e-11) << "node " << k;
        }
    }
} // namespace orbit_problem
