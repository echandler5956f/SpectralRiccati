#pragma once

#include "sre/runtime/cuda_check.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace sre
{
    template <class T>
    class DeviceBuffer
    {
    public:
        DeviceBuffer() = default;
        explicit DeviceBuffer(std::size_t count) : count_(count)
        {
            if (count_ > 0) SRE_CUDA(cudaMalloc(&data_, count_ * sizeof(T)));
        }
        explicit DeviceBuffer(const std::vector<T> &host) : DeviceBuffer(host.size()) { upload(host); }
        DeviceBuffer(const DeviceBuffer &) = delete;
        DeviceBuffer &operator=(const DeviceBuffer &) = delete;
        DeviceBuffer(DeviceBuffer &&other) noexcept
            : data_(std::exchange(other.data_, nullptr)), count_(std::exchange(other.count_, 0))
        {
        }
        DeviceBuffer &operator=(DeviceBuffer &&other) noexcept
        {
            std::swap(data_, other.data_);
            std::swap(count_, other.count_);
            return *this;
        }
        ~DeviceBuffer()
        {
            if (data_) cudaFree(data_);
        }

        T *data() { return data_; }
        const T *data() const { return data_; }
        std::size_t size() const { return count_; }

        void upload(const std::vector<T> &host)
        {
            SRE_CUDA(cudaMemcpy(data_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
        std::vector<T> download() const
        {
            std::vector<T> host(count_);
            SRE_CUDA(cudaMemcpy(host.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
            return host;
        }

    private:
        T *data_ = nullptr;
        std::size_t count_ = 0;
    };
} // namespace sre
