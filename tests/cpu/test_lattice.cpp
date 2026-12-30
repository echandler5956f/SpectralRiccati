#include "sre/chain/chain_steps.cuh"
#include "sre/collocation/collocation_operator.cuh"
#include "sre/cpu/mapping/cpu_mapping.hpp"
#include "sre/cpu/runtime/floating_point_scopes.hpp"
#include "sre/cpu/runtime/host_arrays.hpp"
#include "sre/cpu/sqp/host_lattice_tables.hpp"
#include "sre/lattice/lattice_phases.cuh"
#include "sre/legendre/host_legendre.hpp"
#include "sre/mapping/mapping.hpp"

#include "support/ltv_problem.hpp"
#include "support/morse_oracle.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace sre::cpu
{
    static_assert(IsMapping<CpuMapping>);

    namespace
    {
        template <int N, int Rho, int Depth, class Step, class Real>
        class Lattice
        {
        public:
            Lattice(int stages, int threads)
                : legendre_(stages, Rho), tables_(legendre_.geometry(), 1, stages + 1), transform_(legendre_.tables()),
                  team_(threads), arrays_({stages + 1, 0}, 1), scratch_({stages, 0}, 1), map_(transform_, &team_)
            {
            }

            template <class Problem>
            long long factor(const Problem &problem)
            {
                const NodeGeometry geometry = legendre_.geometry();
                hamiltonians_.resize(std::size_t(PackedHamiltonianSize<N>) * geometry.stages);
                for (int i = 0; i < geometry.stages; ++i)
                    test::storeHamiltonian(problem.at(geometry.nodes[i]), hamiltonians_.data(), geometry.stages, i);
                horizon_ = problem.tau;
                storeSymmetric(problem.terminal_hessian, terminal_hessian_, 1, 0);
                const ThreadTeam::Session session(team_);
                phases().factor(map_);
                return arrays_.get_arrays().morse_indices[0];
            }

            std::vector<double> sweep(const std::vector<double> &residual, double &left)
            {
                const int stages = legendre_.geometry().stages;
                const HostArrays<CollocationScratch<N>> scratch({stages}, 1);
                const CollocationOperator<N> collocation{stages, hamiltonians_.data(), &horizon_, terminal_hessian_,
                                                         scratch.get_arrays()};
                std::vector<double> rates(residual.size()), image(residual.size());
                const ThreadTeam::Session session(team_);
                phases().apply(map_, residual.data(), rates.data());
                collocation.apply(map_, rates.data(), image.data());
                double difference = 0, size = 0;
                for (std::size_t e = 0; e < residual.size(); ++e)
                {
                    difference += (image[e] - residual[e]) * (image[e] - residual[e]);
                    size += residual[e] * residual[e];
                }
                left = std::sqrt(difference / size);
                return rates;
            }

        private:
            LatticePhases<N, Rho, Depth, Step, Real, double> phases() const
            {
                return {tables_.tables(),
                        arrays_.get_arrays(),
                        scratch_.get_arrays(),
                        hamiltonians_.data(),
                        &horizon_,
                        terminal_hessian_,
                        true};
            }

            const FlushSubnormals flush_;
            HostLegendre legendre_;
            HostLatticeTables<Real, Rho, Depth> tables_;
            RowTransform transform_;
            ThreadTeam team_;
            HostArrays<LatticeArrays<N, Rho, Real>> arrays_;
            HostArrays<LatticeScratch<N, Rho, Real, double>> scratch_;
            CpuMapping map_;
            std::vector<double> hamiltonians_;
            double horizon_ = 0, terminal_hessian_[TriangleSize<N>];
        };

        template <int N>
        std::vector<double> polynomialResidual(int stages, int modes)
        {
            std::vector<double> residual(std::size_t(2 * N) * stages);
            for (int d = 0; d < 2 * N; ++d)
                for (int k = 0; k < modes; ++k) residual[std::size_t(d) * stages + k] = std::cos(1.0 + d + 3 * k);
            return residual;
        }

        template <int N, int Rho, int Depth, class Step, class Real = double>
        double sweepResidual(int stages, double variation, int modes)
        {
            Lattice<N, Rho, Depth, Step, Real> lattice(stages, 1);
            lattice.factor(test::LtvProblem<N>(3, 2.0, variation));
            double left;
            lattice.sweep(polynomialResidual<N>(stages, modes), left);
            return left;
        }

        template <class Step>
        void expectSweepSolvesCollocation()
        {
            // One mode per view represents constant data and forcing exactly.
            EXPECT_LT((sweepResidual<1, 1, 12, Step>(32, 0.0, 1)), 1e-12);
            EXPECT_LT((sweepResidual<4, 1, 12, Step>(32, 0.0, 1)), 1e-12);
            EXPECT_LT((sweepResidual<14, 1, 12, Step, float>(32, 0.0, 1)), 1e-5);
            const double coarse = sweepResidual<5, 2, 8, Step>(32, 0.5, 4),
                         fine = sweepResidual<5, 2, 8, Step>(64, 0.5, 4);
            EXPECT_LT(coarse, 1e-3);
            EXPECT_GT(coarse / fine, 0.8 * 16);
        }

        TEST(CpuLattice, RiccatiKalmanSweepSolvesCollocation) { expectSweepSolvesCollocation<RiccatiKalmanStep>(); }
        TEST(CpuLattice, ResolventSweepSolvesCollocation) { expectSweepSolvesCollocation<ResolventStep>(); }

        TEST(CpuLattice, ThreadsKeepEveryDigit)
        {
            constexpr int N = 4, kStages = 33;
            const std::vector<double> residual = polynomialResidual<N>(kStages, 4);
            std::vector<double> rates[2];
            for (int parallel = 0; parallel < 2; ++parallel)
            {
                Lattice<N, 2, 16, RiccatiKalmanStep, float> lattice(kStages, parallel ? 4 : 1);
                double left;
                lattice.factor(test::LtvProblem<N>(3, 4.0, 0.5));
                rates[parallel] = lattice.sweep(residual, left);
            }
            EXPECT_EQ(rates[1], rates[0]);
        }

        template <int N, class Step, class Real>
        void expectCollocatedMorseIndex()
        {
            constexpr int kStages = 64;
            const test::ReferenceRule rule = test::referenceRule(kStages);
            Lattice<N, 2, 2, Step, Real> lattice(kStages, 2);
            for (const test::InertiaProblem<N> &problem : test::mixedInertiaProblems<N>())
                EXPECT_EQ(lattice.factor(problem), test::collocatedMorse(problem, rule));
        }

        TEST(CpuLattice, CountsTheCollocatedMorseIndex)
        {
            expectCollocatedMorseIndex<1, RiccatiKalmanStep, double>();
            expectCollocatedMorseIndex<2, ResolventStep, float>();
            expectCollocatedMorseIndex<6, RiccatiKalmanStep, float>();
            expectCollocatedMorseIndex<6, ResolventStep, double>();
        }
    } // namespace
} // namespace sre::cpu
