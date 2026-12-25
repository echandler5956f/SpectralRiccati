#include "fast/node_spreader.hpp"

#include "fast/field_chunk.hpp"
#include "fast/grid_position.cuh"
#include "fast/window.hpp"
#include "fast/window_taps.cuh"
#include "sre/runtime/cuda_check.hpp"

#include <cstddef>

namespace sre::legendre
{
    namespace
    {
        constexpr int SamplesPerBlock = 128;
        constexpr int Below = WindowWidth / 2, Above = WindowReach;

        struct BlockNodes
        {
            double *coordinate;
            double *scaled;
            int *anchor;
            int *piece;
        };

        __device__ BlockNodes blockNodes(double *shared, int capacity, int fields)
        {
            int *integers = reinterpret_cast<int *>(shared + static_cast<std::size_t>(1 + fields) * capacity);
            return {shared, shared + capacity, integers, integers + capacity};
        }

        __host__ std::size_t blockNodesBytes(int capacity, int fields)
        {
            return (sizeof(double) * (1 + fields) + 2 * sizeof(int)) * capacity;
        }

        __global__ void spreadNodes(GridLayout layout, int node_capacity, int nodes_per_sample,
                                    const double *angle_offsets, const double *weights, const double *table,
                                    const double *values, double2 *grid, int fields)
        {
            extern __shared__ double shared[];
            const BlockNodes nodes = blockNodes(shared, node_capacity, fields);
            const long first = blockIdx.x * static_cast<long>(SamplesPerBlock), fine_size = 2 * layout.half_size;
            const long node_begin = nodesThrough(first - Below - 1, layout);
            const int count = static_cast<int>(nodesThrough(first + SamplesPerBlock + Above, layout) - node_begin);
            for (int i = threadIdx.x; i < count; i += blockDim.x)
            {
                const long node = node_begin + i;
                const GridPosition position = nodePosition(node, layout, angle_offsets[node]);
                const TapPoint point = tapPoint(position.offset);
                nodes.anchor[i] = static_cast<int>(position.anchor - first);
                nodes.piece[i] = point.piece;
                nodes.coordinate[i] = point.u;
                for (int c = 0; c < fields; ++c)
                    nodes.scaled[c * node_capacity + i] =
                        weights[node] * values[static_cast<std::size_t>(c) * layout.stages + node];
            }
            __syncthreads();
            const long sample = first + threadIdx.x;
            if (sample >= fine_size) return;
            double sum[ChunkFields] = {};
            // Stepping every lane through a uniform nodes_per_sample trip count with zeroed out-of-range weights keeps
            // warp FP64 multiply-adds free of branch divergence.
            const long denominator = 2 * layout.stages + 1;
            const auto gather = [&](long target)
            {
                const long lowest = target - Below;
                int i =
                    static_cast<int>(max(0L, (lowest - nodes.anchor[0]) * denominator / (4 * layout.half_size) - 2));
                while (i < count && nodes.anchor[i] < lowest) ++i;
                for (int taken = 0; taken < nodes_per_sample; ++taken, ++i)
                {
                    const int at = min(i, count - 1), tap = static_cast<int>(target - nodes.anchor[at] + WindowReach);
                    const double value = windowTap(table, {nodes.piece[at], nodes.coordinate[at]}, max(tap, 0));
                    const double weight = i < count && tap >= 0 ? value : 0.0;
#pragma unroll
                    for (int c = 0; c < ChunkFields; ++c)
                        if (c < fields) sum[c] = fma(weight, nodes.scaled[c * node_capacity + at], sum[c]);
                }
            };
            gather(threadIdx.x);
            // Even cosine symmetry reflects boundary window tails across 0 and pi.
            if (sample < Below) gather(-1 - sample - first);
            if (sample >= fine_size - Below) gather(2 * fine_size - 1 - sample - first);
#pragma unroll
            for (int c = 0; c < ChunkFields; ++c)
                if (c < fields)
                    *fineSampleSlot(grid + static_cast<std::size_t>(c) * layout.half_size, layout.half_size, sample) =
                        sum[c];
        }
    } // namespace

    NodeSpreader::NodeSpreader(int stages, long half_size, const double *angle_offsets, const double *weights,
                               const double *window_table)
        : layout_(stages, half_size), angle_offsets_(angle_offsets), weights_(weights), window_table_(window_table),
          node_capacity_(static_cast<int>((SamplesPerBlock + Below + Above + 2) / layout_.nodeSpacing()) + 2),
          nodes_per_sample_(static_cast<int>(WindowWidth / (layout_.nodeSpacing() - kNodeDrift)) + 1)
    {
    }

    void NodeSpreader::spread(const double *values, double2 *grid, int fields, cudaStream_t stream) const
    {
        const unsigned blocks = static_cast<unsigned>((2 * layout_.half_size + SamplesPerBlock - 1) / SamplesPerBlock);
        spreadNodes<<<blocks, SamplesPerBlock, blockNodesBytes(node_capacity_, fields), stream>>>(
            layout_, node_capacity_, nodes_per_sample_, angle_offsets_, weights_, window_table_, values, grid, fields);
        SRE_CUDA(cudaGetLastError());
    }
} // namespace sre::legendre
