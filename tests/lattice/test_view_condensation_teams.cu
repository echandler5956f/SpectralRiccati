#include "sre/chain/chain_steps.cuh"
#include "sre/lattice/lattice_phases.cuh"
#include "sre/lattice/spectral_riccati_lattice.cuh"
#include "sre/mapping/grid_mapping.cuh"
#include "sre/runtime/batch_storage.hpp"

#include "../support/ltv_problem.hpp"
#include "../support/reference_transform.cuh"

#include <gtest/gtest.h>

#include <vector>

namespace sre
{
    namespace
    {
        constexpr int N = 14, Rho = 6, Depth = 128, Stages = 14;

        template <class Step>
        std::vector<float> condenseFirst(int copies)
        {
            const std::vector<test::LtvProblem<N>> problems(copies, test::LtvProblem<N>(1, 1.0, 0.6));
            const test::ReferenceTransform transform(Stages, Rho);
            const test::BatchData<N> data(problems, transform.get_rule().nodes);
            DeviceBuffer<double> hamiltonians(data.hamiltonians.size()), horizons(data.horizons.size()),
                terminal(data.terminal_hessians.size());
            hamiltonians.upload(data.hamiltonians);
            horizons.upload(data.horizons);
            terminal.upload(data.terminal_hessians);
            const SpectralRiccatiLattice<N, Rho, Depth, Step, float> storage(transform.get_geometry(), copies);
            const auto lattice = storage.phases(hamiltonians.data(), horizons.data(), terminal.data(), false);
            GridMapping map(copies, transform);
            map.on(nullptr, {}, [&] { lattice.factor(map); });
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const int views = storage.get_shape().views;
            const std::vector<float> triples = download(storage.get_arrays().triples.data,
                                                        std::size_t(TripleSize<N>) * views),
                                     maps = download(storage.get_arrays().forcing_maps.data,
                                                     std::size_t(ForcingMapSize<N, Rho>) * views);
            std::vector<float> first = triples;
            first.insert(first.end(), maps.begin(), maps.end());
            return first;
        }

        // A single problem condenses on multi-block cluster teams while a batch past resident cluster capacity falls
        // back to single-block teams with identical tile reductions.
        template <class Step>
        void expectTeamsAgree()
        {
            if (!deviceHasClusters()) GTEST_SKIP() << "this GPU has no thread-block clusters";
            using Phases = LatticePhases<N, Rho, Depth, Step, float>;
            constexpr int Clustered = kItemClusterBlocks * Phases::CondenseWidth;
            const int views = Stages + 1, past_clusters = teamSlots<Clustered, typename Phases::Condense>() / views + 1;
            EXPECT_EQ(condenseFirst<Step>(1), condenseFirst<Step>(past_clusters));
        }

        TEST(ViewCondensationTeams, ResolventClustersMatchBlocks) { expectTeamsAgree<ResolventStep>(); }
        TEST(ViewCondensationTeams, RiccatiKalmanClustersMatchBlocks) { expectTeamsAgree<RiccatiKalmanStep>(); }
    } // namespace
} // namespace sre
