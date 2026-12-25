#pragma once

#include "fast/field_chunk.hpp"
#include "fast/grid_layout.hpp"

#include <cuda_runtime.h>

namespace sre::legendre
{
    // NodeSampler evaluates the Type-II NUFFT interpolation stage at the Gauss-Legendre nodes in FP64, where FloatPair
    // accumulation would raise transform error from 3e-15 to 4e-14.
    class NodeSampler
    {
    public:
        NodeSampler(int stages, long half_size, const double *angle_offsets, const double *window_table);

        void sample(const double2 *grid, double *values, const FieldChunk &chunk, cudaStream_t stream) const;

    private:
        GridLayout layout_;
        const double *angle_offsets_;
        const double *window_table_;
        int window_capacity_;
    };
} // namespace sre::legendre
