#pragma once

#include <cuda_runtime.h>

namespace sre::legendre
{
    struct RuleArrays
    {
        double *angle_offsets;
        double *nodes;
        double *complements;
        double *weights;
        double *view_widths;
    };

    // For stage counts above DenseMaxStages, Bogaert's closed-form asymptotic series evaluates the Gauss-Legendre rule
    // directly on the GPU without iteration. Rearranging the angle series around the uniform cosine grid emits each
    // node's small angular perturbation without leading-digit cancellation.
    void computeDeviceRule(int stages, RuleArrays arrays, cudaStream_t stream);
} // namespace sre::legendre
