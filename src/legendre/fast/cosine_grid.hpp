#pragma once

#include "sre/runtime/device_buffer.hpp"

#include <cuda_runtime.h>
#include <cufft.h>

#include <cstddef>
#include <mutex>
#include <vector>

namespace sre::legendre
{
    // The smallest 5-smooth half-size M >= modes gives at least 2x oversampling while keeping cuFFT on fast radix-2,
    // 3, and 5 factorizations.
    long cosineGridHalfSize(int modes);

    // CosineGrid evaluates a 2M-point midpoint discrete cosine transform through one in-place M-point complex cuFFT
    // per field. Each mode is pre-divided by the Kaiser-Bessel transform psi_hat to deconvolve the spatial NUFFT
    // window. Each field occupies M double2 entries, with cosine modes in the leading .x slots and spatial samples
    // folded in fineSample order.
    class CosineGrid
    {
    public:
        CosineGrid(int modes, long half_size);
        ~CosineGrid();
        CosineGrid(const CosineGrid &) = delete;
        CosineGrid &operator=(const CosineGrid &) = delete;

        int get_mode_count() const { return modes_; }
        long get_half_size() const { return half_size_; }
        std::size_t get_work_area_size() const { return work_area_size_; }
        std::size_t get_device_bytes() const;

        void toGrid(double2 *grid, int fields, double2 *work_area, cudaStream_t stream) const;
        void fromGrid(double2 *grid, int fields, double2 *work_area, cudaStream_t stream) const;

    private:
        struct Plan
        {
            int batch;
            cufftHandle handle;
        };

        void transform(double2 *grid, int fields, int direction, double2 *work_area, cudaStream_t stream) const;

        int modes_;
        long half_size_;
        std::vector<Plan> plans_;
        // Each cuFFT handle stores its bound stream and work area internally, so plans_lock_ serializes plan
        // configuration and launch across host threads.
        mutable std::mutex plans_lock_;
        std::size_t work_area_size_;
        DeviceBuffer<double> inverse_window_;
    };
} // namespace sre::legendre
