#pragma once

#include "sre/legendre/dense_product_tables.hpp"
#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/linalg/double_float.hpp"
#include "sre/runtime/batch_mask.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <stdexcept>

namespace sre
{
    // LegendreTransform maps shifted Legendre modes to Gauss-Legendre nodal values in (7) and local view modes in
    // (46). Every call enqueues device work asynchronously without host synchronization, making all transforms safe
    // inside CUDA Graph capture. The transform holds only immutable tables and FFT plans, while callers supply a
    // device workspace of get_workspace_bytes() bytes so concurrent solvers can share one instance.
    class LegendreTransform
    {
    public:
        virtual ~LegendreTransform() = default;

        virtual DenseProductTables get_dense_tables() const { return {}; }
        virtual std::size_t get_workspace_bytes() const { return 0; }

        void product(Product product, const double *in, double *out, const BatchItems &fields, char *workspace,
                     cudaStream_t stream) const
        {
            switch (product)
            {
            case Product::Synthesis:
                return synthesize(in, out, fields, workspace, stream);
            case Product::Analysis:
                return analyze(in, out, fields, workspace, stream);
            case Product::ViewProjection:
                return projectViews(in, out, fields, workspace, stream);
            }
        }
        void product(Product product, const float *in, float *out, const BatchItems &fields, char *,
                     cudaStream_t stream) const
        {
            productInFloat(product, in, out, fields, stream);
        }
        virtual void productInFloat(Product, const float *, float *, const BatchItems &, cudaStream_t) const
        {
            throw std::logic_error("this transform's products take double fields only");
        }

        virtual void synthesize(const double *modes, double *values, const BatchItems &fields, char *workspace,
                                cudaStream_t stream) const = 0;
        virtual void analyze(const double *values, double *modes, const BatchItems &fields, char *workspace,
                             cudaStream_t stream) const = 0;
        virtual void projectViews(const double *modes, double *local, const BatchItems &fields, char *workspace,
                                  cudaStream_t stream) const = 0;

    protected:
        template <class Field>
        static void requireSeparate(const Field *in, const Field *out)
        {
            if (in == out) throw std::invalid_argument("LegendreTransform: a product cannot overwrite its input");
        }
    };

    // Stage counts up to DenseMaxStages use parity-split dense products in Real, whereas larger grids switch to the
    // fast float-pair transform. The fast path retains full accuracy for field magnitudes between 2^-70 and 2^100.
    template <class Real = double>
    std::unique_ptr<LegendreTransform> makeLegendreTransform(const GaussLegendreRule &rule, int view_modes);

    extern template std::unique_ptr<LegendreTransform> makeLegendreTransform<double>(const GaussLegendreRule &, int);
    extern template std::unique_ptr<LegendreTransform> makeLegendreTransform<DoubleFloat>(const GaussLegendreRule &,
                                                                                          int);
    extern template std::unique_ptr<LegendreTransform> makeLegendreTransform<float>(const GaussLegendreRule &, int);
} // namespace sre
