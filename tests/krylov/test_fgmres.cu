#include "sre/chain/chain_steps.cuh"
#include "sre/collocation/collocation_operator.cuh"
#include "sre/krylov/fgmres.cuh"
#include "sre/krylov/fgmres_storage.cuh"
#include "sre/lattice/lattice_phases.cuh"
#include "sre/lattice/spectral_riccati_lattice.cuh"
#include "sre/mapping/grid_mapping.cuh"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/captured_graph.hpp"

#include "../support/ltv_problem.hpp"
#include "../support/reference_transform.cuh"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr int N = 4;
        constexpr int Pair = 2 * N;
        constexpr double kTolerance = 1e-12;
        constexpr double kAgreement = 1e-9;
        constexpr int kMaxIterations = 200;

        template <class Lattice>
        struct Operators
        {
            Lattice lattice;
            CollocationOperator<N> collocation;

            SRE_MAPPED
            template <class Map>
            SRE_HD void precondition(Map &map, const double *v, double *z) const
            {
                lattice.apply(map, v, z);
            }
            SRE_MAPPED
            template <class Map>
            SRE_HD void apply(Map &map, const double *z, double *w) const
            {
                collocation.apply(map, z, w);
            }
        };

        struct Solution
        {
            std::vector<double> x;
            std::vector<int> iterations, converged;
        };

        template <int Rho>
        class FactoredBatch
        {
        public:
            FactoredBatch(const std::vector<test::LtvProblem<N>> &problems, int s)
                : batch_(int(problems.size())), length_(long(Pair) * s), transform_(s, Rho),
                  data_(problems, transform_.get_rule().nodes), hamiltonians_(data_.hamiltonians.size()),
                  forcing_(data_.forcing.size()), horizons_(data_.horizons.size()),
                  terminal_(data_.terminal_hessians.size()), anchors_(data_.anchors.size()), map_(batch_, transform_),
                  collocation_scratch_(CollocationScratch<N>{s}, batch_), lattice_(transform_.get_geometry(), batch_),
                  rhs_(batch_ * length_), solution_(batch_ * length_)
            {
                hamiltonians_.upload(data_.hamiltonians);
                forcing_.upload(data_.forcing);
                horizons_.upload(data_.horizons);
                terminal_.upload(data_.terminal_hessians);
                anchors_.upload(data_.anchors);
                collocation_ = {s, hamiltonians_.data(), horizons_.data(), terminal_.data(),
                                collocation_scratch_.get_arrays()};
                map_.on(nullptr, {},
                        [&]
                        {
                            collocation_.rightHandSide(map_, forcing_.data(), anchors_.data(), rhs_.data());
                            lattice().factor(map_);
                        });
                SRE_CUDA(cudaDeviceSynchronize());
            }

            long get_length() const { return length_; }
            DeviceBuffer<double> &get_rhs() { return rhs_; }
            DeviceBuffer<double> &get_solution() { return solution_; }

            Solution solve(int cycle_length, BatchMask problems)
            {
                cudaStream_t stream;
                SRE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
                const FgmresStorage<double> storage(batch_, length_, cycle_length);
                const Fgmres<double> fgmres = storage.solver(kMaxIterations, kTolerance);
                const Operators<Lattice> operators{lattice(), collocation_};
                const CapturedGraph graph(
                    stream, [&](cudaStream_t cs)
                    { map_.on(cs, problems, [&] { fgmres.solve(map_, operators, rhs_.data(), solution_.data()); }); });
                graph.launch(stream);
                SRE_CUDA(cudaStreamSynchronize(stream));
                SRE_CUDA(cudaStreamDestroy(stream));
                return {solution_.download(), download(storage.get_arrays().iterations, batch_),
                        download(storage.get_arrays().converged, batch_)};
            }

            std::vector<Eigen::MatrixXd> denseOperators()
            {
                const long count = batch_ * length_;
                DeviceBuffer<double> unit(count), image(count);
                std::vector<Eigen::MatrixXd> dense(batch_, Eigen::MatrixXd(length_, length_));
                for (long c = 0; c < length_; ++c)
                {
                    std::vector<double> e(count, 0.0);
                    for (int b = 0; b < batch_; ++b) e[b * length_ + c] = 1.0;
                    unit.upload(e);
                    map_.on(nullptr, {}, [&] { collocation_.apply(map_, unit.data(), image.data()); });
                    const std::vector<double> column = image.download();
                    for (int b = 0; b < batch_; ++b)
                        for (long r = 0; r < length_; ++r) dense[b](r, c) = column[b * length_ + r];
                }
                return dense;
            }

        private:
            using Lattice = LatticePhases<N, Rho, 4, ResolventStep>;
            Lattice lattice() const
            {
                return lattice_.phases(hamiltonians_.data(), horizons_.data(), terminal_.data(), false);
            }

            int batch_;
            long length_;
            test::ReferenceTransform transform_;
            test::BatchData<N> data_;
            DeviceBuffer<double> hamiltonians_, forcing_, horizons_, terminal_, anchors_;
            GridMapping map_;
            BatchStorage<CollocationScratch<N>> collocation_scratch_;
            CollocationOperator<N> collocation_{};
            SpectralRiccatiLattice<N, Rho, 4, ResolventStep> lattice_;
            DeviceBuffer<double> rhs_, solution_;
        };

        template <int Rho>
        void solveAndCompare(int s, int cycle_length, int expected_max_iterations)
        {
            FactoredBatch<Rho> system({test::LtvProblem<N>(3, 3.0, 0.6), test::LtvProblem<N>(4, 3.0, 0.6)}, s);
            const Solution solution = system.solve(cycle_length, {});
            const std::vector<Eigen::MatrixXd> dense = system.denseOperators();
            const std::vector<double> r = system.get_rhs().download();
            const long length = system.get_length();
            for (int b = 0; b < int(dense.size()); ++b)
            {
                const Eigen::VectorXd exact =
                    dense[b].fullPivLu().solve(Eigen::Map<const Eigen::VectorXd>(r.data() + b * length, length));
                const Eigen::VectorXd mine = Eigen::Map<const Eigen::VectorXd>(solution.x.data() + b * length, length);
                const double error = (mine - exact).norm() / exact.norm();
                std::printf("s = %d rho = %d problem %d: %d iterations, converged %d, error %.2e\n", s, Rho, b,
                            solution.iterations[b], solution.converged[b], error);
                EXPECT_TRUE(solution.converged[b]);
                EXPECT_LE(solution.iterations[b], expected_max_iterations);
                EXPECT_LT(error, kAgreement);
            }
        }
    } // namespace

    TEST(Fgmres, SolvesCollocationWithLatticePreconditioner) { solveAndCompare<2>(32, 20, 8); }
    TEST(Fgmres, RestartsAndStillConverges) { solveAndCompare<1>(32, 2, 40); }

    TEST(Fgmres, NonFiniteAndMaskedProblemsLeaveTheBatch)
    {
        constexpr double kUntouched = 7.0;
        const test::LtvProblem<N> problem(3, 3.0, 0.6);
        FactoredBatch<1> system({problem, problem, problem}, 32);
        const Solution clean = system.solve(2, {});

        const long length = system.get_length();
        std::vector<double> rhs = system.get_rhs().download();
        for (long e = 0; e < length; ++e) rhs[length + e] = NAN;
        system.get_rhs().upload(rhs);
        system.get_solution().upload(std::vector<double>(3 * length, kUntouched));
        DeviceBuffer<int> flags(3);
        flags.upload({1, 1, 0});
        const Solution solution = system.solve(2, {flags.data()});

        EXPECT_EQ(solution.iterations[0], clean.iterations[0]);
        EXPECT_TRUE(solution.converged[0]);
        for (long e = 0; e < length; ++e) EXPECT_EQ(solution.x[e], clean.x[e]);
        EXPECT_EQ(solution.iterations[1], 0);
        EXPECT_FALSE(solution.converged[1]);
        for (long e = 0; e < length; ++e) EXPECT_EQ(solution.x[2 * length + e], kUntouched);
    }
} // namespace sre
