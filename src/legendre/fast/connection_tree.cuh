#pragma once

#include "fast/field_chunk.hpp"

#include <cuda_runtime.h>

namespace sre::legendre
{
    inline constexpr int ConnectionOrder = 18;
    inline constexpr int MaxLeaf = 64;
    inline constexpr int LambdaTableSize = 4 * MaxLeaf;

    // Reversing tree slot p to size - 1 - p turns the lower-triangular transpose sum into the same upper-triangular
    // FMM sweep while keeping zero-padded tail slots away from singular small kernel arguments.
    struct ConnectionTree
    {
        int modes;
        int levels;
        int leaf;
        bool reversed;

        __host__ __device__ long size() const { return static_cast<long>(leaf) << levels; }
        __host__ __device__ long multipoleBoxes() const { return (1L << (levels + 1)) - 4; }
        __host__ __device__ long localBoxes() const { return (1L << levels) - 4; }
    };

    template <class Real>
    struct StridedFields
    {
        Real *data;
        long pitch;
        long stride;

        __host__ __device__ Real &operator()(int field, long entry) const
        {
            return data[field * pitch + entry * stride];
        }
    };

    __device__ inline long modeAt(const ConnectionTree &tree, int parity, long position)
    {
        const long index = tree.reversed ? tree.size() - 1 - position : position;
        const long mode = 2 * index + parity;
        return index >= 0 && mode < tree.modes ? mode : -1;
    }

    __device__ inline long pairArgument(const ConnectionTree &tree, int parity, long sum)
    {
        return tree.reversed ? 2 * (tree.size() - 1) + parity - sum : sum + parity;
    }

    template <class Pointer>
    __device__ inline Pointer expansionOf(Pointer expansions, long boxes, int parity, int level, long box, int fields)
    {
        return expansions + ((parity * boxes + (1L << level) - 4 + box) * ConnectionOrder) * fields;
    }
} // namespace sre::legendre
