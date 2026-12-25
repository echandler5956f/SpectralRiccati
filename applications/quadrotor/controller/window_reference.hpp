#pragma once

#include "reference_targets.hpp"

#include <cuda_runtime.h>

namespace sre::quadrotor
{
    class WindowReference
    {
    public:
        virtual ~WindowReference() = default;
        virtual void record(const ReferenceTargets &targets, cudaStream_t stream) const = 0;
    };
} // namespace sre::quadrotor
