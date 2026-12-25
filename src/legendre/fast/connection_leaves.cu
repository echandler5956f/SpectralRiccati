#include "fast/connection_kernel.cuh"
#include "fast/connection_passes.hpp"
#include "sre/runtime/cuda_check.hpp"

#include <algorithm>
#include <cmath>

namespace sre::legendre
{
    namespace
    {
        // Leaf kernels target at least 24 resident warps per SM to hide PairSum latency, narrowing per-thread field
        // batching from four fields toward one on shallow trees.
        constexpr int kWarpsPerProcessor = 24;
        constexpr int MaxLeafLanes = 4;
        constexpr int kResidentLeafBlocks = 8;
        constexpr int MomentThreads = 16 * ConnectionOrder;
        constexpr int MaxMomentLeaves = 4;

        __host__ __device__ int groupsOf(int fields, int lanes) { return (fields + lanes - 1) / lanes; }
        __host__ __device__ int momentLeaves(int fields, int lanes)
        {
            const int leaves = MomentThreads / (2 * ConnectionOrder * groupsOf(fields, lanes));
            return leaves < MaxMomentLeaves ? leaves : MaxMomentLeaves;
        }

        __device__ void stageSources(const ConnectionPass &pass, int parity, long position, int staged, FloatPair *row)
        {
            const long mode = modeAt(pass.tree, parity, position);
            const ModeScale scale = modeScale(pass.tree, true, mode);
            for (int c = 0; c < staged; ++c)
                row[c] = mode >= 0 && c < pass.chunk.count ? scaled(splitDouble(pass.in(c, mode)), scale)
                                                           : FloatPair{0.0f, 0.0f};
        }

        template <int Lanes>
        __global__ void leafMoments(ConnectionPass pass)
        {
            extern __shared__ float4 source_words[];
            FloatPair *source = reinterpret_cast<FloatPair *>(source_words);
            const ConnectionTree &tree = pass.tree;
            const int groups = groupsOf(pass.chunk.count, Lanes), staged = groups * Lanes;
            const int leaves = momentLeaves(pass.chunk.count, Lanes);
            const long first_box = blockIdx.x * static_cast<long>(leaves);
            for (int e = threadIdx.x; e < leaves * 2 * tree.leaf; e += blockDim.x)
            {
                const int row = e / tree.leaf, j = e % tree.leaf;
                stageSources(pass, row % 2, (first_box + row / 2) * tree.leaf + j, staged,
                             source + (row * MaxLeaf + j) * staged);
            }
            __syncthreads();
            const int a = threadIdx.x % ConnectionOrder, group = threadIdx.x / ConnectionOrder % groups,
                      row = threadIdx.x / ConnectionOrder / groups;
            const long box = first_box + row / 2;
            PairSum sum[Lanes] = {};
            for (int j = 0; j < tree.leaf; ++j)
            {
                const FloatPair weight = pass.leaf_interpolation[j * ConnectionOrder + a];
                FloatPair values[Lanes];
                loadPairs<Lanes>(source + (row * MaxLeaf + j) * staged + group * Lanes, values);
#pragma unroll
                for (int c = 0; c < Lanes; ++c) accumulate(sum[c], weight, values[c]);
            }
            double *moments =
                expansionOf(pass.multipoles, tree.multipoleBoxes(), row % 2, tree.levels, box, pass.chunk.count);
#pragma unroll
            for (int c = 0; c < Lanes; ++c)
                if (group * Lanes + c < pass.chunk.count)
                    moments[a * pass.chunk.count + group * Lanes + c] = toDouble(total(sum[c]));
        }

        constexpr int HeldValues = (ConnectionOrder * ChunkFields + MaxLeaf - 1) / MaxLeaf;

        template <int Lanes>
        __global__ void leafEvaluate(ConnectionPass pass)
        {
            __shared__ float4 source_words[2 * MaxLeaf * ChunkFields / 2];
            __shared__ float4 local_words[ConnectionOrder * ChunkFields / 2];
            __shared__ float difference_hi[2 * MaxLeaf], difference_lo[2 * MaxLeaf];
            __shared__ float pair_hi[3 * MaxLeaf], pair_lo[3 * MaxLeaf];
            FloatPair *source = reinterpret_cast<FloatPair *>(source_words);
            FloatPair *local = reinterpret_cast<FloatPair *>(local_words);
            const ConnectionTree &tree = pass.tree;
            const int fields = pass.chunk.count, staged = groupsOf(fields, Lanes) * Lanes;
            const long box = blockIdx.x, first = box * tree.leaf;
            const int parity = blockIdx.y;
            {
                float *scratch = reinterpret_cast<float *>(source_words);
                const TranslationPlanes planes = {scratch, scratch + TranslationEntries,
                                                  scratch + 2 * TranslationEntries,
                                                  scratch + 2 * TranslationEntries + ConnectionOrder * ChunkFields};
                const double *parent =
                    expansionOf(pass.locals, tree.localBoxes(), parity, tree.levels - 1, box / 2, fields);
                double expansion[HeldValues];
                for (int n = 0, e = threadIdx.x; e < ConnectionOrder * fields; e += blockDim.x, ++n)
                    expansion[n] = fromParent(pass.child_interpolation, static_cast<int>(box % 2), parent, e / fields,
                                              e % fields, fields);
                for (int separation = 2; separation <= 3; ++separation)
                {
                    if (!inInteractionList(tree.levels, box, separation)) continue;
                    stageTranslation(tree, parity, tree.levels, box, separation, pass.points,
                                     levelFactors(pass.difference_factors, tree.levels),
                                     expansionOf(pass.multipoles, tree.multipoleBoxes(), parity, tree.levels,
                                                 box + separation, fields),
                                     fields, planes);
                    __syncthreads();
                    for (int n = 0, e = threadIdx.x; e < ConnectionOrder * fields; e += blockDim.x, ++n)
                        expansion[n] += toDouble(translated(planes, e / fields, e % fields, fields));
                    __syncthreads();
                }
                for (int n = 0, e = threadIdx.x; e < ConnectionOrder * fields; e += blockDim.x, ++n)
                    local[e / fields * staged + e % fields] = splitDouble(expansion[n]);
                for (int e = threadIdx.x; e < ConnectionOrder * staged; e += blockDim.x)
                    if (e % staged >= fields) local[e] = {0.0f, 0.0f};
            }
            for (int r = threadIdx.x; r < 2 * tree.leaf; r += blockDim.x)
            {
                stageSources(pass, parity, first + r, staged, source + r * staged);
                difference_hi[r] = pass.lambda[r].hi;
                difference_lo[r] = pass.lambda[r].lo;
            }
            for (int m = threadIdx.x; m < 3 * tree.leaf; m += blockDim.x)
            {
                const long argument = pairArgument(tree, parity, 2 * first + m);
                const FloatPair value =
                    argument < 0
                        ? FloatPair{0.0f, 0.0f}
                        : (argument < LambdaTableSize ? pass.lambda[argument] : lambdaSeries(integerPair(argument)));
                pair_hi[m] = value.hi;
                pair_lo[m] = value.lo;
            }
            __syncthreads();
            const int j = threadIdx.x % MaxLeaf, lane = threadIdx.x / MaxLeaf * Lanes;
            const long mode = modeAt(tree, parity, first + j);
            if (j >= tree.leaf || mode < 0) return;
            PairSum far[Lanes] = {}, near[Lanes] = {};
            FloatPair values[Lanes];
            for (int a = 0; a < ConnectionOrder; ++a)
            {
                const FloatPair weight = pass.leaf_interpolation[j * ConnectionOrder + a];
                loadPairs<Lanes>(local + a * staged + lane, values);
#pragma unroll
                for (int c = 0; c < Lanes; ++c) accumulate(far[c], weight, values[c]);
            }
            // Sweeping from the farthest source r down to j sums smaller distant terms before larger diagonal entries.
            for (int r = 2 * tree.leaf - 1; r >= j; --r)
            {
                const FloatPair entry =
                    quickProduct({difference_hi[r - j], difference_lo[r - j]}, {pair_hi[j + r], pair_lo[j + r]});
                loadPairs<Lanes>(source + r * staged + lane, values);
#pragma unroll
                for (int c = 0; c < Lanes; ++c) accumulate(near[c], entry, values[c]);
            }
            const ModeScale scale = modeScale(tree, false, mode);
#pragma unroll
            for (int c = 0; c < Lanes; ++c)
                if (lane + c < fields && pass.chunk.writes(lane + c))
                    pass.out(lane + c, mode) = toDouble(scaled(total(near[c], far[c]), scale));
        }

        template <class Launch>
        void withLanes(const ConnectionPass &pass, Launch launch)
        {
            switch (pass.lanes)
            {
            case 4:
                return launch(4, leafMoments<4>, leafEvaluate<4>);
            case 2:
                return launch(2, leafMoments<2>, leafEvaluate<2>);
            default:
                return launch(1, leafMoments<1>, leafEvaluate<1>);
            }
        }
    } // namespace

    int leafLanes(int fields, int levels, int processors)
    {
        const double resident =
            std::min(static_cast<double>(kResidentLeafBlocks), std::ldexp(2.0, levels) / processors);
        int lanes = MaxLeafLanes;
        while (lanes / 2 >= fields || (lanes > 1 && 2 * groupsOf(fields, lanes) * resident < kWarpsPerProcessor))
            lanes /= 2;
        return lanes;
    }

    void launchLeafMoments(const ConnectionPass &pass, cudaStream_t stream)
    {
        withLanes(pass,
                  [&](int lanes, auto moments, auto)
                  {
                      const int groups = groupsOf(pass.chunk.count, lanes),
                                leaves = momentLeaves(pass.chunk.count, lanes);
                      const unsigned blocks = (1u << pass.tree.levels) / leaves;
                      moments<<<blocks, leaves * 2 * groups * ConnectionOrder,
                                sizeof(FloatPair) * leaves * 2 * MaxLeaf * groups * lanes, stream>>>(pass);
                  });
        SRE_CUDA(cudaGetLastError());
    }

    void launchLeafEvaluate(const ConnectionPass &pass, cudaStream_t stream)
    {
        withLanes(
            pass,
            [&](int lanes, auto, auto evaluate)
            {
                evaluate<<<dim3(1u << pass.tree.levels, 2), MaxLeaf * groupsOf(pass.chunk.count, lanes), 0, stream>>>(
                    pass);
            });
        SRE_CUDA(cudaGetLastError());
    }
} // namespace sre::legendre
