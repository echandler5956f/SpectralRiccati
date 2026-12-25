#pragma once

#include "window_reference.hpp"

#include "../reference/fourier_reference.cuh"

#include "sre/runtime/device_buffer.hpp"

namespace sre::quadrotor
{
    class FourierWindow final : public WindowReference
    {
    public:
        FourierWindow() : reference_(1) {}

        void set(const FourierReference &reference);
        void record(const ReferenceTargets &targets, cudaStream_t stream) const override;

    private:
        DeviceBuffer<FourierReference> reference_;
    };
} // namespace sre::quadrotor
