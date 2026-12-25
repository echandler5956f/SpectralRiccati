#include "fast/node_sampler.hpp"

#include "fast/field_chunk.hpp"
#include "fast/grid_position.cuh"
#include "fast/window.hpp"
#include "fast/window_taps.cuh"
#include "sre/runtime/cuda_check.hpp"

#include <cmath>
#include <cstddef>

namespace sre::legendre
{
    namespace
    {
        constexpr int NodesPerBlock = 128;

        __global__ void sampleNodes(GridLayout layout, int window_capacity, const double *angle_offsets,
                                    const double *table, const double2 *grid, double *values, FieldChunk chunk)
        {
            const int fields = chunk.count;
            extern __shared__ double window[];
            const long first = blockIdx.x * static_cast<long>(NodesPerBlock);
            const long begin = nodeAnchor(first, layout) - 1 - WindowReach;
            for (int e = threadIdx.x; e < window_capacity * fields; e += blockDim.x)
                window[e] =
                    fineSample(grid + static_cast<std::size_t>(e / window_capacity) * layout.half_size,
                               layout.half_size, reflectFine(begin + e % window_capacity, 2 * layout.half_size));
            __syncthreads();
            const long node = first + threadIdx.x;
            if (node >= layout.stages) return;
            const GridPosition position = nodePosition(node, layout, angle_offsets[node]);
            double taps[WindowWidth];
            windowTaps(table, tapPoint(position.offset), taps);
            const double *samples = window + (position.anchor - WindowReach - begin);
#pragma unroll
            for (int c = 0; c < ChunkFields; ++c)
            {
                if (c >= fields) break;
                if (!chunk.writes(c)) continue;
                double sum = 0.0;
#pragma unroll
                for (int tap = 0; tap < WindowWidth; ++tap)
                    sum = fma(taps[tap], samples[c * window_capacity + tap], sum);
                values[static_cast<std::size_t>(c) * layout.stages + node] = sum;
            }
        }
    } // namespace

    NodeSampler::NodeSampler(int stages, long half_size, const double *angle_offsets, const double *window_table)
        : layout_(stages, half_size), angle_offsets_(angle_offsets), window_table_(window_table),
          window_capacity_(static_cast<int>(std::ceil((NodesPerBlock - 1) * layout_.nodeSpacing())) + WindowWidth + 3)
    {
    }

    void NodeSampler::sample(const double2 *grid, double *values, const FieldChunk &chunk, cudaStream_t stream) const
    {
        const unsigned blocks = static_cast<unsigned>((layout_.stages + NodesPerBlock - 1) / NodesPerBlock);
        sampleNodes<<<blocks, NodesPerBlock, sizeof(double) * chunk.count * window_capacity_, stream>>>(
            layout_, window_capacity_, angle_offsets_, window_table_, grid, values, chunk);
        SRE_CUDA(cudaGetLastError());
    }
} // namespace sre::legendre
