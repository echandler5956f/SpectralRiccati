#include "sre/chain/chain_steps.cuh"
#include "sre/lattice/spectral_riccati_lattice.cuh"
#include "sre/lattice/view_fields.cuh"
#include "sre/mapping/grid_mapping.cuh"
#include "sre/runtime/batch_storage.hpp"

#include "../support/ltv_problem.hpp"
#include "../support/reference_transform.cuh"

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

namespace sre
{
    namespace
    {
        template <class T>
        bool sameBits(const std::vector<T> &a, const std::vector<T> &b)
        {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
        }

        template <int N, class Step>
        class Factorization
        {
        public:
            static constexpr int Rho = 2, Depth = 16;
            using Lattice = SpectralRiccatiLattice<N, Rho, Depth, Step, float>;
            using Phases = typename Lattice::Phases;

            Factorization(int stages, double horizon)
                : views_(stages + 1), transform_(stages, Rho), storage_(transform_.get_geometry(), 1),
                  map_(1, transform_)
            {
                const std::vector<test::LtvProblem<N>> problems = {test::LtvProblem<N>(3, horizon, 0.6)};
                const test::BatchData<N> data(problems, transform_.get_rule().nodes);
                hamiltonians_ = DeviceBuffer<double>(data.hamiltonians);
                horizons_ = DeviceBuffer<double>(data.horizons);
                terminal_ = DeviceBuffer<double>(data.terminal_hessians);
            }

            void factor()
            {
                map_.on(nullptr, {}, [&] { phases().factor(map_); });
                SRE_CUDA(cudaDeviceSynchronize());
            }
            void certify()
            {
                const Phases p = phases();
                const ViewFields<float, N, Rho> fields{
                    p.tables.shape,         p.tables.view_widths,     p.horizons,  p.nodal_hamiltonians,
                    p.tables.stencil_first, p.tables.stencil_weights, p.a.triples, p.a.forcing_maps};
                map_.on(nullptr, {},
                        [&]
                        {
                            map_.template spreadItems<Phases::CertifyWidth>(
                                views_, typename Phases::Certify{fields, {p.tables.depth_bounds}, p.a.candidates});
                        });
                SRE_CUDA(cudaDeviceSynchronize());
            }
            std::vector<int> depths() const { return download(storage_.get_arrays().candidates, views_); }
            std::vector<float> matrices() const
            {
                const auto &a = storage_.get_arrays();
                std::vector<float> all;
                auto append = [&](const auto &field)
                {
                    const std::vector<float> entries = download(field.data, field.size(views_));
                    all.insert(all.end(), entries.begin(), entries.end());
                };
                append(a.forcing_maps), append(a.triples), append(a.value_hessians), append(a.transitions);
                return all;
            }

        private:
            Phases phases() const
            {
                return storage_.phases(hamiltonians_.data(), horizons_.data(), terminal_.data(), true);
            }

            long views_;
            test::ReferenceTransform transform_;
            Lattice storage_;
            GridMapping map_;
            DeviceBuffer<double> hamiltonians_, horizons_, terminal_;
        };

        // Independent warps in a block team execute asynchronously between barriers, so any missing barrier exposes
        // non-deterministic bit differences across repeated factorizations.
        template <int N, class Step>
        void expectRepeats(int stages, int repeats)
        {
            Factorization<N, Step> factorization(stages, 40.0);
            factorization.factor();
            const std::vector<int> depths = factorization.depths();
            const std::vector<float> matrices = factorization.matrices();
            for (int run = 1; run < repeats; ++run)
            {
                factorization.factor();
                ASSERT_EQ(factorization.depths(), depths) << "run " << run << " of " << N << " states";
                ASSERT_TRUE(sameBits(factorization.matrices(), matrices)) << "run " << run << " of " << N << " states";
            }
        }

        // Repeated depth certification catches race conditions on views sitting near a truncation threshold.
        template <int N>
        void expectRepeatedDepths(int stages, int repeats)
        {
            Factorization<N, ResolventStep> factorization(stages, 40.0);
            factorization.certify();
            const std::vector<int> depths = factorization.depths();
            for (int run = 1; run < repeats; ++run)
            {
                factorization.certify();
                ASSERT_EQ(factorization.depths(), depths) << "run " << run << " of " << N << " states";
            }
        }

        TEST(FactorizationRepeats, WarpTeams) { expectRepeats<13, ResolventStep>(128, 100); }
        TEST(FactorizationRepeats, BlockTeams)
        {
            expectRepeats<36, ResolventStep>(256, 40);
            expectRepeats<72, ResolventStep>(256, 20);
            expectRepeats<36, RiccatiKalmanStep>(128, 20);
        }
        TEST(FactorizationRepeats, CertifiedDepths)
        {
            expectRepeatedDepths<36>(1024, 1000);
            expectRepeatedDepths<72>(1024, 400);
        }
    } // namespace
} // namespace sre
