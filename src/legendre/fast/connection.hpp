#pragma once

#include "fast/connection_tree.cuh"
#include "fast/float_pair.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace sre::legendre
{
    // For the fast transform of Section VI-E, Hale and Townsend [17] connect shifted Legendre modes on [0, 1] to
    // Chebyshev cosine modes under c = sin^2(theta / 2). With Lambda(z) = Gamma(z + 1/2) / Gamma(z + 1), the kernel
    // factors into Lambda((k - n)/2) Lambda((k + n)/2). Because Lambda is smooth away from the diagonal, each parity
    // evaluates in O(s) work via a 1D fast multipole sum. Near-field and M2L sums use FloatPair and PairSum across
    // [2^-70, 2^100], whereas M2M and L2L transfers use FP64.
    class Connection
    {
    public:
        explicit Connection(int modes);

        void toChebyshev(StridedFields<const double> legendre, StridedFields<double> chebyshev, int fields,
                         double *expansions, cudaStream_t stream) const;
        void fromChebyshev(StridedFields<const double> chebyshev, StridedFields<double> legendre,
                           const FieldChunk &chunk, double *expansions, cudaStream_t stream) const;

        std::size_t get_expansion_count() const;
        std::size_t get_device_bytes() const;

    private:
        void transform(bool reversed, StridedFields<const double> in, StridedFields<double> out,
                       const FieldChunk &chunk, double *expansions, cudaStream_t stream) const;

        ConnectionTree tree_;
        int processors_;
        DeviceBuffer<FloatPair> lambda_;
        DeviceBuffer<FloatPair> points_;
        DeviceBuffer<FloatPair> difference_factors_;
        DeviceBuffer<FloatPair> leaf_interpolation_;
        DeviceBuffer<double> child_interpolation_;
    };
} // namespace sre::legendre
