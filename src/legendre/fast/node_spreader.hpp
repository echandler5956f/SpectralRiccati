#pragma once

#include "fast/grid_layout.hpp"

#include <cuda_runtime.h>

namespace sre::legendre
{
    // NodeSpreader weights nodal values by the Gauss-Legendre weights b_j and performs the Type-I NUFFT adjoint spread
    // onto CosineGrid so analysis is the exact transpose of synthesis on B * values.
    class NodeSpreader
    {
    public:
        NodeSpreader(int stages, long half_size, const double *angle_offsets, const double *weights,
                     const double *window_table);

        void spread(const double *values, double2 *grid, int fields, cudaStream_t stream) const;

    private:
        GridLayout layout_;
        const double *angle_offsets_;
        const double *weights_;
        const double *window_table_;
        int node_capacity_;
        int nodes_per_sample_;
    };
} // namespace sre::legendre
