#include "fast/connection_kernel.cuh"
#include "fast/connection_passes.hpp"
#include "sre/runtime/cuda_check.hpp"

#include <algorithm>

namespace sre::legendre
{
    namespace
    {
        // Fusing multiple FMM levels into one subtree kernel avoids per-level launch overhead. Upward M2M blocks run
        // per field across seven levels, whereas downward blocks share M2L kernel staging across all chunk fields and
        // fuse two levels so sibling boxes do not serialize.
        constexpr int UpwardStageLevels = 7;
        constexpr int DownwardStageLevels = 2;
        constexpr int UpwardThreads = 16 * ConnectionOrder;
        constexpr int DownwardThreads = 352;

        __global__ void upwardSubtrees(ConnectionPass pass, int root_level, int deepest)
        {
            const ConnectionTree &tree = pass.tree;
            const long root = blockIdx.x, boxes = tree.multipoleBoxes();
            const int parity = blockIdx.y / pass.chunk.count, field = blockIdx.y % pass.chunk.count;
            for (int level = deepest; level >= root_level; --level)
            {
                const long first = root << (level - root_level);
                const int count = ConnectionOrder << (level - root_level);
                for (int e = threadIdx.x; e < count; e += blockDim.x)
                {
                    const long box = first + e / ConnectionOrder;
                    const int a = e % ConnectionOrder;
                    double sum = 0.0;
                    for (int child = 0; child < 2; ++child)
                    {
                        const double *moments =
                            expansionOf(pass.multipoles, boxes, parity, level + 1, 2 * box + child, pass.chunk.count);
                        for (int b = 0; b < ConnectionOrder; ++b)
                            sum = fma(pass.child_interpolation[(child * ConnectionOrder + a) * ConnectionOrder + b],
                                      moments[b * pass.chunk.count + field], sum);
                    }
                    expansionOf(pass.multipoles, boxes, parity, level, box,
                                pass.chunk.count)[a * pass.chunk.count + field] = sum;
                }
                __syncthreads();
            }
        }

        __global__ void downwardSubtrees(ConnectionPass pass, int root_level, int deepest)
        {
            __shared__ float kernel_hi[TranslationEntries], kernel_lo[TranslationEntries];
            __shared__ float moment_hi[ConnectionOrder * ChunkFields], moment_lo[ConnectionOrder * ChunkFields];
            const TranslationPlanes planes = {kernel_hi, kernel_lo, moment_hi, moment_lo};
            const ConnectionTree &tree = pass.tree;
            const long root = blockIdx.x;
            const int parity = blockIdx.y, a = threadIdx.x / pass.chunk.count, field = threadIdx.x % pass.chunk.count;
            const bool sums = a < ConnectionOrder;
            for (int level = root_level; level <= deepest; ++level)
            {
                const long first = root << (level - root_level);
                for (long box = first; box < first + (1L << (level - root_level)); ++box)
                {
                    double sum = 0.0;
                    if (level > 2 && sums)
                        sum = fromParent(
                            pass.child_interpolation, static_cast<int>(box % 2),
                            expansionOf(pass.locals, tree.localBoxes(), parity, level - 1, box / 2, pass.chunk.count),
                            a, field, pass.chunk.count);
                    for (int separation = 2; separation <= 3; ++separation)
                    {
                        if (!inInteractionList(level, box, separation)) continue;
                        stageTranslation(tree, parity, level, box, separation, pass.points,
                                         levelFactors(pass.difference_factors, level),
                                         expansionOf(pass.multipoles, tree.multipoleBoxes(), parity, level,
                                                     box + separation, pass.chunk.count),
                                         pass.chunk.count, planes);
                        __syncthreads();
                        if (sums) sum += toDouble(translated(planes, a, field, pass.chunk.count));
                        __syncthreads();
                    }
                    if (sums)
                        expansionOf(pass.locals, tree.localBoxes(), parity, level, box,
                                    pass.chunk.count)[a * pass.chunk.count + field] = sum;
                }
                __syncthreads();
            }
        }

        template <class Visit>
        void forEachStageDown(int last, int depth, Visit visit)
        {
            for (int first = 2; first <= last; first += depth) visit(first, std::min(last, first + depth - 1));
        }
        template <class Visit>
        void forEachStageUp(int last, int depth, Visit visit)
        {
            for (int deepest = last; deepest >= 2; deepest -= depth) visit(std::max(2, deepest - depth + 1), deepest);
        }
    } // namespace

    void launchUpward(const ConnectionPass &pass, cudaStream_t stream)
    {
        forEachStageUp(pass.tree.levels - 1, UpwardStageLevels,
                       [&](int first, int last)
                       {
                           upwardSubtrees<<<dim3(1u << first, 2 * pass.chunk.count), UpwardThreads, 0, stream>>>(
                               pass, first, last);
                       });
        SRE_CUDA(cudaGetLastError());
    }

    void launchDownward(const ConnectionPass &pass, cudaStream_t stream)
    {
        forEachStageDown(
            pass.tree.levels - 1, DownwardStageLevels, [&](int first, int last)
            { downwardSubtrees<<<dim3(1u << first, 2), DownwardThreads, 0, stream>>>(pass, first, last); });
        SRE_CUDA(cudaGetLastError());
    }
} // namespace sre::legendre
