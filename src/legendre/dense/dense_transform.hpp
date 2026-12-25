#pragma once

#include "dense/dense_tables.hpp"
#include "sre/legendre/legendre_transform.hpp"
#include "sre/linalg/double_float.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <cuda_runtime.h>

namespace sre::legendre
{
    template <class Real>
    class DenseTransform final : public LegendreTransform
    {
    public:
        explicit DenseTransform(DenseShape shape);

        void synthesize(const double *modes, double *values, const BatchItems &fields, char *workspace,
                        cudaStream_t stream) const override;
        void analyze(const double *values, double *modes, const BatchItems &fields, char *workspace,
                     cudaStream_t stream) const override;
        void projectViews(const double *modes, double *local, const BatchItems &fields, char *workspace,
                          cudaStream_t stream) const override;
        void productInFloat(Product product, const float *in, float *out, const BatchItems &fields,
                            cudaStream_t stream) const override;
        DenseProductTables get_dense_tables() const override;

    private:
        template <class Field>
        void launch(Product product, const Field *in, Field *out, const BatchItems &fields, cudaStream_t stream) const;

        DenseShape shape_;
        long target_blocks_;
        DeviceBuffer<Real> synthesis_;
        DeviceBuffer<Real> analysis_;
        DeviceBuffer<Real> view_modes_;
    };

    extern template class DenseTransform<double>;
    extern template class DenseTransform<DoubleFloat>;
    extern template class DenseTransform<float>;
} // namespace sre::legendre
