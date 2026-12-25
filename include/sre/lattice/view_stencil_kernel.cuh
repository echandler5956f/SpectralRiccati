#pragma once

#include "sre/collocation/node_geometry.hpp"
#include "sre/lattice/view_stencil.cuh"

namespace sre
{
    template <int Rho>
    __global__ void viewStencilsKernel(NodeGeometry geometry, int views, int *first, double *weights)
    {
        constexpr int Nodes = StencilWidth<Rho>;
        const int v = blockIdx.x * blockDim.x + threadIdx.x;
        if (v >= views) return;
        const ViewStencil<Rho> stencil = viewStencil<Rho>(geometry, v);
        first[v] = stencil.first;
        for (int k = 0; k < Rho; ++k)
            for (int i = 0; i < Nodes; ++i) weights[(k * Nodes + i) * long(views) + v] = stencil.weights[k][i];
    }
} // namespace sre
