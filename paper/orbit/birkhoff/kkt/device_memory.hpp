#pragma once

#include "sre/runtime/cuda_check.hpp"

#include <algorithm>
#include <cstddef>

namespace birkhoff
{
    class DeviceMemory
    {
    public:
        DeviceMemory() : initial_bytes_(usedBytes()), peak_bytes_(initial_bytes_) {}

        void sample() { peak_bytes_ = std::max(peak_bytes_, usedBytes()); }

        std::size_t get_initial_bytes() const { return initial_bytes_; }
        std::size_t get_peak_bytes() const { return peak_bytes_; }

    private:
        static std::size_t usedBytes()
        {
            std::size_t free = 0, total = 0;
            SRE_CUDA(cudaMemGetInfo(&free, &total));
            return total - free;
        }

        std::size_t initial_bytes_, peak_bytes_;
    };
} // namespace birkhoff
