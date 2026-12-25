#pragma once

#include "fast/field_chunk.hpp"
#include "fast/grid_layout.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace sre::legendre
{
    // ViewProjector evaluates the inter-node local modal projections of (46) in O(s) work from the oversampled cosine
    // grid. Each block folds local Gauss quadrature weights, shifted Legendre modes, and Kaiser-Bessel taps into one
    // weight table before contracting across all chunk fields in a single pass.
    class ViewProjector
    {
    public:
        ViewProjector(int stages, long half_size, int view_modes, const double *angle_offsets,
                      const double *window_table);

        void project(const double2 *grid, double *local, const FieldChunk &chunk, cudaStream_t stream) const;

        std::size_t get_device_bytes() const { return sizeof(double) * (shifts_.size() + basis_.size()); }

    private:
        GridLayout layout_;
        int view_modes_;
        int points_;
        int view_slots_;
        int views_per_block_;
        int window_capacity_;
        const double *angle_offsets_;
        const double *window_table_;
        DeviceBuffer<double> shifts_;
        DeviceBuffer<double> basis_;
    };
} // namespace sre::legendre
