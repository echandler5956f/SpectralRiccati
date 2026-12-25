#pragma once

#include "fast/connection_tree.cuh"
#include "fast/float_pair.hpp"

#include <cuda_runtime.h>

namespace sre::legendre
{
    struct ConnectionPass
    {
        ConnectionTree tree;
        StridedFields<const double> in;
        StridedFields<double> out;
        FieldChunk chunk;
        int lanes;
        const FloatPair *lambda;
        const FloatPair *points;
        const FloatPair *difference_factors;
        const FloatPair *leaf_interpolation;
        const double *child_interpolation;
        double *multipoles;
        double *locals;
    };

    int leafLanes(int fields, int levels, int processors);

    void launchLeafMoments(const ConnectionPass &pass, cudaStream_t stream);
    void launchUpward(const ConnectionPass &pass, cudaStream_t stream);
    void launchDownward(const ConnectionPass &pass, cudaStream_t stream);
    void launchLeafEvaluate(const ConnectionPass &pass, cudaStream_t stream);
} // namespace sre::legendre
