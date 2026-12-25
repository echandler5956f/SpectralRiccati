#include "sre/chain/chain_steps.cuh"
#include "sre/gains/chart_queries.cuh"
#include "sre/gains/rational_chart.cuh"
#include "sre/lattice/spectral_riccati_lattice.cuh"
#include "sre/mapping/grid_mapping.cuh"

#include "../support/ltv_problem.hpp"
#include "../support/reference_transform.cuh"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr int N = 4;
        constexpr int QueryCount = 41;

        std::vector<Square<double, N>> riccati(const test::LtvProblem<N> &p, const std::vector<double> &queries)
        {
            constexpr int kSteps = 200000;
            auto rate = [&](double c, const Square<double, N> &x)
            {
                const test::HamiltonianBlocks<N> h = p.at(c);
                return -1.0 * (h.curvature + transpose(h.drift) * x + x * h.drift - x * h.authority * x);
            };
            std::vector<Square<double, N>> out(queries.size());
            Square<double, N> x = p.terminal_hessian;
            const double h = -p.tau / kSteps;
            std::size_t next = queries.size();
            for (int step = kSteps; step >= 0; --step)
            {
                const double c = double(step) / kSteps;
                while (next > 0 && queries[next - 1] >= c - 0.5 / kSteps)
                {
                    out[next - 1] = x;
                    --next;
                }
                if (step == 0) break;
                const Square<double, N> k1 = rate(c, x);
                const Square<double, N> k2 = rate(c + 0.5 * h / p.tau, x + (0.5 * h) * k1);
                const Square<double, N> k3 = rate(c + 0.5 * h / p.tau, x + (0.5 * h) * k2);
                const Square<double, N> k4 = rate(c + h / p.tau, x + h * k3);
                x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            }
            return out;
        }

        double chartError(int s)
        {
            const test::LtvProblem<N> problem(5, 2.0, 0.5);
            const test::ReferenceTransform transform(s, 2);
            const test::BatchData<N> data({problem}, transform.get_rule().nodes);
            DeviceBuffer<double> hamiltonians(data.hamiltonians.size()), horizons(1), terminal(TriangleSize<N>);
            hamiltonians.upload(data.hamiltonians);
            horizons.upload(data.horizons);
            terminal.upload(data.terminal_hessians);
            const SpectralRiccatiLattice<N, 2, 8, ResolventStep> storage(transform.get_geometry(), 1);
            const auto lattice = storage.phases(hamiltonians.data(), horizons.data(), terminal.data(), true);
            GridMapping map(1, transform);
            map.on(nullptr, {}, [&] { lattice.factor(map); });

            // Setting B and R to the identity reduces the rational gain chart in (49) directly to the negated value
            // Hessian.
            std::vector<double> identity(std::size_t(N) * N * s, 0.0);
            for (int d = 0; d < N; ++d)
                for (int i = 0; i < s; ++i) identity[std::size_t(d * N + d) * s + i] = 1.0;
            const DeviceBuffer<double> unit(identity), zero(std::vector<double>(identity.size(), 0.0));
            std::vector<double> times(QueryCount);
            for (int q = 0; q < QueryCount; ++q) times[q] = double(q) / (QueryCount - 1);
            const RationalChart<N, N> chart(1, s);
            const auto phases =
                chart.phases(storage.get_arrays().value_hessians.data, storage.get_arrays().filter_covariances.data,
                             unit.data(), zero.data(), unit.data());
            map.on(nullptr, {}, [&] { phases(map); });
            ChartQueries<N, N> queries(transform.get_geometry(), transform, times);
            queries.evaluate(chart, nullptr);
            const std::vector<double> k = queries.get_gains().download();
            const std::vector<Square<double, N>> exact = riccati(problem, times);
            double worst = 0;
            for (int q = 0; q < QueryCount; ++q)
                for (int e = 0; e < N * N; ++e)
                    worst =
                        std::max(worst, std::fabs(-k[q * N * N + e] - exact[q].entries[e]) / (1 + maxAbs(exact[q])));
            return worst;
        }
    } // namespace

    TEST(RationalChart, ConvergesToTheRiccatiSolution)
    {
        double previous = 0;
        for (int s : {16, 32, 64})
        {
            const double error = chartError(s);
            std::printf("s = %d: max |P_SRE - P| / (1 + |P|) over [0, 1] = %.3e\n", s, error);
            if (previous > 0) EXPECT_LT(error, previous / 4);
            previous = error;
        }
        EXPECT_LT(previous, 1e-6);
    }
} // namespace sre
