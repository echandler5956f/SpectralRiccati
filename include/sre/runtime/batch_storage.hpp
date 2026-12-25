#pragma once

#include "sre/runtime/batch_arrays.hpp"
#include "sre/runtime/cuda_check.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace sre
{
    template <class Arrays>
    class BatchStorage
    {
    public:
        BatchStorage(const Arrays &shape, long batch)
            : bytes_(arrayBytes(shape, batch)), arrays_(arraysAt(shape, bytes_.data(), batch))
        {
            if (bytes_.size() > 0) SRE_CUDA(cudaMemset(bytes_.data(), 0, bytes_.size()));
        }

        const Arrays &get_arrays() const { return arrays_; }

    private:
        DeviceBuffer<char> bytes_;
        Arrays arrays_;
    };

    template <class T>
    void upload(T *device, const std::vector<T> &host)
    {
        SRE_CUDA(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    template <class T>
    std::vector<T> download(const T *device, std::size_t count)
    {
        std::vector<T> host(count);
        SRE_CUDA(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
} // namespace sre
