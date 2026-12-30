// Repeating one intra-kernel phase 200 times and subtracting the empty-launch baseline isolates microsecond phase cost
// inside a fused team launch.
#include "sre/chain/chain_steps.cuh"
#include "sre/collocation/collocation_operator.cuh"
#include "sre/krylov/fgmres_storage.cuh"
#include "sre/lattice/lattice_phases.cuh"
#include "sre/lattice/spectral_riccati_lattice.cuh"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/mapping/grid_mapping.cuh"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/captured_graph.hpp"

#include "support/ltv_problem.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace
{
    using namespace sre;
    constexpr int kStages = 64, Rho = 2, kCycleLength = 40, kRepetitions = 200, kLaunches = 15;

    struct Nothing
    {
        __device__ void operator()(int, int) const {}
    };

    enum Phase
    {
        kBarrier,
        kSynthesis,
        kAnalysis,
        kProjection,
        kForcing,
        kScan,
        kOffsets,
        kPairs,
        kAdd,
        kIntegrate,
        kProduct,
        kPrecondition,
        kApply,
        kNorm,
        kOrthogonalize16,
        kDots16,
        kPhases
    };
    const char *const kNames[kPhases] = {"barrier",      "synthesis",   "analysis",      "view projection",
                                         "view forcing", "affine scan", "state offsets", "nodal pairs",
                                         "add",          "integrate",   "nodal product", "precondition",
                                         "apply",        "norm",        "CGS pass, 16",  "dots, 16"};

    template <int N, class K>
    struct PhaseProgram
    {
        static constexpr int Pair = 2 * N;
        using Lattice = LatticePhases<N, Rho, 2, ResolventStep, float, K>;
        int phase, repetitions;
        Lattice lattice;
        CollocationOperator<N, K> collocation;
        FgmresArrays<K> krylov;
        const K *x;
        K *y;

        SRE_HD PhaseProgram from(long b) const
        {
            return {phase,
                    repetitions,
                    lattice.from(b),
                    collocation.from(b),
                    fromProblem(krylov, b),
                    x + b * krylov.length,
                    y + b * krylov.length};
        }

        SRE_MAPPED
        template <class Map>
        SRE_HD void operator()(Map &map) const
        {
            const auto &a = lattice.a;
            const auto &scratch = lattice.scratch;
            const int s = lattice.tables.shape.stages, views = lattice.tables.shape.views,
                      rows = krylov.cycle_length + 1;
            const TransitionProducts<float, N> products{
                {a.transitions.data, a.transition_levels.data, a.transitions.Stored}};
            for (int k = 0; k < repetitions; ++k) switch (phase)
                {
                case kBarrier:
                    map.threads(0, Nothing{});
                    break;
                case kSynthesis:
                    map.transform(Product::Synthesis, x, y, Pair);
                    break;
                case kAnalysis:
                    map.transform(Product::Analysis, x, y, Pair);
                    break;
                case kProjection:
                    map.transform(Product::ViewProjection, x, scratch.local_forcing.data, Pair);
                    break;
                case kForcing:
                    map.template lightItems<Lattice::ViewWidth>(
                        views, ViewForcing<float, Rho, N, K>{lattice.tables.shape, lattice.tables.view_widths,
                                                             lattice.horizons, scratch.local_forcing, a.forcing_maps,
                                                             a.value_hessians, a.transitions, a.resolvents,
                                                             scratch.gradient_offsets, scratch.state_offsets});
                    break;
                case kScan:
                    foldAndSweep<Lattice::AffineWidth>(
                        map, lattice.tables.levels,
                        AffineSweep<float, N, true>{
                            products,
                            {scratch.gradient_offsets.data, scratch.offset_levels.data,
                             scratch.gradient_offsets.Stored},
                            {scratch.gradients.data, scratch.sweep_levels.data, scratch.gradients.Stored}});
                    break;
                case kOffsets:
                    map.template lightItems<Lattice::ViewWidth>(
                        views, StateOffsets<float, N>{lattice.tables.shape, a.authorities, scratch.gradients,
                                                      scratch.state_offsets});
                    break;
                case kPairs:
                    map.template lightItems<Lattice::ViewWidth>(
                        s, NodalPairs<float, N, K>{lattice.tables.shape, scratch.states, scratch.gradients,
                                                   a.value_hessians, scratch.nodal_rates});
                    break;
                case kAdd:
                    map.threads(fieldRuns<K>(long(Pair) * s), Sum<K>{long(Pair) * s, x, scratch.local_forcing.data, y});
                    break;
                case kIntegrate:
                    map.threads(long(Pair) * s,
                                IntegrateModes<N, K>{s, collocation.horizons, collocation.terminal_hessians, nullptr, x,
                                                     collocation.scratch.first});
                    break;
                case kProduct:
                    map.threads(long(Pair) * s, NodalProduct<N, K>{s, collocation.nodal_hamiltonians, x, nullptr,
                                                                   nullptr, collocation.scratch.first});
                    break;
                case kPrecondition:
                    lattice.apply(map, x, y);
                    break;
                case kApply:
                    collocation.apply(map, x, y);
                    break;
                case kNorm:
                    dotProducts(map, krylov.length, krylov.stride, 1, rows, 2, x, x, krylov.partials, krylov.squares);
                    break;
                case kOrthogonalize16:
                    dotProducts(map, krylov.length, krylov.stride, 16, rows, rows, krylov.basis, y, krylov.partials,
                                krylov.first);
                    map.threads(
                        fieldRuns<K>(krylov.length),
                        SubtractCombination<K>{krylov.length, krylov.stride, 16, rows, krylov.basis, krylov.first, y});
                    break;
                case kDots16:
                    dotProducts(map, krylov.length, krylov.stride, 16, rows, rows, krylov.basis, y, krylov.partials,
                                krylov.first);
                    break;
                }
        }
    };

    template <int N, class K>
    void run(int batch)
    {
        constexpr int Pair = 2 * N;
        const GaussLegendreRule rule(kStages);
        const auto transform = makeLegendreTransform<float>(rule, Rho);
        const NodeGeometry geometry{kStages, rule.get_nodes(), rule.get_complements(), rule.get_weights(),
                                    rule.get_view_widths()};
        const std::vector<double> nodes = download(rule.get_nodes(), kStages);
        std::vector<test::LtvProblem<N>> problems;
        for (int b = 0; b < batch; ++b) problems.emplace_back(b + 1, 3.0, 0.6);
        const test::BatchData<N> data(problems, std::vector<long double>(nodes.begin(), nodes.end()));
        DeviceBuffer<K> hamiltonians(data.hamiltonians.size());
        DeviceBuffer<double> forcing(data.forcing.size()), horizons(data.horizons.size()),
            terminal(data.terminal_hessians.size()), anchors(data.anchors.size());
        hamiltonians.upload(std::vector<K>(data.hamiltonians.begin(), data.hamiltonians.end()));
        forcing.upload(data.forcing);
        horizons.upload(data.horizons);
        terminal.upload(data.terminal_hessians);
        anchors.upload(data.anchors);

        const long length = long(Pair) * kStages;
        const BatchStorage<CollocationScratch<N, K>> scratch(CollocationScratch<N, K>{kStages}, batch);
        const CollocationOperator<N, K> collocation{kStages, hamiltonians.data(), horizons.data(), terminal.data(),
                                                    scratch.get_arrays()};
        const SpectralRiccatiLattice<N, Rho, 2, ResolventStep, float, K> lattices(geometry, batch);
        const auto lattice = lattices.phases(hamiltonians.data(), horizons.data(), terminal.data(), false);
        const FgmresStorage<K> krylov(batch, length, kCycleLength);
        DeviceBuffer<K> x(batch * length), y(batch * length);
        GridMapping map(batch, *transform);
        map.on(nullptr, {},
               [&]
               {
                   collocation.rightHandSide(map, forcing.data(), anchors.data(), x.data());
                   lattice.factor(map);
                   lattice.apply(map, x.data(), y.data());
               });
        SRE_CUDA(cudaDeviceSynchronize());
        cudaStream_t stream;
        SRE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const auto microseconds = [&](int phase, int repetitions)
        {
            const PhaseProgram<N, K> program{phase,    repetitions, lattice, collocation, krylov.get_arrays(),
                                             x.data(), y.data()};
            std::vector<double> times;
            for (int launch = 0; launch < kLaunches; ++launch)
            {
                const auto start = std::chrono::steady_clock::now();
                map.on(stream, {}, [&] { map.fuse(program); });
                SRE_CUDA(cudaStreamSynchronize(stream));
                times.push_back(
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            }
            std::nth_element(times.begin(), times.begin() + kLaunches / 2, times.end());
            return times[kLaunches / 2];
        };
        const double empty = microseconds(kBarrier, 0);
        std::printf("n = %d, fields in FP%d, batch %d (a launch: %.1f us):", N, int(8 * sizeof(K)), batch, empty);
        for (int phase = 0; phase < kPhases; ++phase)
            std::printf("%s %s %.2f us", phase % 4 == 0 ? "\n " : ",", kNames[phase],
                        (microseconds(phase, kRepetitions) - empty) / kRepetitions);
        std::printf("\n");
        SRE_CUDA(cudaStreamDestroy(stream));
    }
} // namespace

int main(int argc, char **argv)
{
    const int batch = argc > 1 ? std::atoi(argv[1]) : 8;
    run<2, double>(batch);
    run<2, float>(batch);
    run<6, double>(batch);
    run<6, float>(batch);
    run<8, double>(batch);
    run<8, float>(batch);
    return 0;
}
