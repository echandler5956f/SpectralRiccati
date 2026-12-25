#include "dense/dense_transform.hpp"

#include "dense/parity_products.cuh"
#include "sre/linalg/double_float.hpp"
#include "sre/runtime/cuda_check.hpp"

#include <type_traits>
#include <vector>

namespace sre::legendre
{
    namespace
    {
        // Two 8-warp blocks per SM saturate FP64 throughput while hiding cross-warp reduction latency. Narrowing the
        // field batch factor F from 8 toward 1 on small batches keeps all SMs occupied before reusing table loads.
        constexpr int BlocksPerProcessor = 2;

        long ceilDivide(long a, long b) { return (a + b - 1) / b; }

        template <class Launch>
        void forFieldWidth(long tiles, long fields, long target_blocks, Launch &&launch)
        {
            const auto fills = [&](long width) { return tiles * ceilDivide(fields, width) >= target_blocks; };
            if (fills(8)) launch(std::integral_constant<int, 8>{});
            else if (fills(4)) launch(std::integral_constant<int, 4>{});
            else if (fills(2)) launch(std::integral_constant<int, 2>{});
            else launch(std::integral_constant<int, 1>{});
            SRE_CUDA(cudaGetLastError());
        }

        template <class Real, class Field>
        void evenOdd(const EvenOddShape &shape, long target_blocks, const Real *matrix, const Field *in, Field *out,
                     const BatchItems &fields, cudaStream_t stream)
        {
            const long tiles = ceilDivide(shape.groups * shape.rows, LanesPerWarp);
            forFieldWidth(tiles, fields.count, target_blocks,
                          [&](auto width)
                          {
                              constexpr int F = decltype(width)::value;
                              evenOddProduct<Real, F, Field>
                                  <<<dim3(tiles, ceilDivide(fields.count, F)), Slices * LanesPerWarp, 0, stream>>>(
                                      shape, matrix, in, out, fields);
                          });
        }

        template <class Real, class Field>
        void folded(const FoldedShape &shape, long target_blocks, const Real *matrix, const Field *in, Field *out,
                    const BatchItems &fields, cudaStream_t stream)
        {
            const long tiles = 2 * ceilDivide(shape.half_modes, LanesPerWarp);
            forFieldWidth(tiles, fields.count, target_blocks,
                          [&](auto width)
                          {
                              constexpr int F = decltype(width)::value;
                              foldedProduct<Real, F, Field>
                                  <<<dim3(tiles, ceilDivide(fields.count, F)), Slices * LanesPerWarp, 0, stream>>>(
                                      shape, matrix, in, out, fields);
                          });
        }

        template <class Real>
        DeviceBuffer<Real> roundedTable(const std::vector<double> &table)
        {
            DeviceBuffer<Real> device(table.size());
            device.upload(std::vector<Real>(table.begin(), table.end()));
            return device;
        }
    } // namespace

    template <class Real>
    DenseTransform<Real>::DenseTransform(DenseShape shape) : shape_(shape)
    {
        int device = 0;
        SRE_CUDA(cudaGetDevice(&device));
        cudaDeviceProp properties{};
        SRE_CUDA(cudaGetDeviceProperties(&properties, device));
        target_blocks_ = static_cast<long>(BlocksPerProcessor) * properties.multiProcessorCount;
        const DenseTables tables = buildDenseTables(shape);
        synthesis_ = roundedTable<Real>(tables.synthesis);
        analysis_ = roundedTable<Real>(tables.analysis);
        view_modes_ = roundedTable<Real>(tables.view_modes);
    }

    template <class Real>
    template <class Field>
    void DenseTransform<Real>::launch(Product product, const Field *in, Field *out, const BatchItems &fields,
                                      cudaStream_t stream) const
    {
        requireSeparate(in, out);
        switch (product)
        {
        case Product::Synthesis:
            return evenOdd({shape_.stages, shape_.halfNodes(), 1, shape_.stages}, target_blocks_, synthesis_.data(), in,
                           out, fields, stream);
        case Product::Analysis:
            return folded({shape_.stages, shape_.halfNodes(), shape_.halfModes()}, target_blocks_, analysis_.data(), in,
                          out, fields, stream);
        case Product::ViewProjection:
            return evenOdd({shape_.stages, shape_.halfViews(), shape_.view_modes, shape_.stages + 1}, target_blocks_,
                           view_modes_.data(), in, out, fields, stream);
        }
    }

    template <class Real>
    void DenseTransform<Real>::synthesize(const double *modes, double *values, const BatchItems &fields, char *,
                                          cudaStream_t stream) const
    {
        launch(Product::Synthesis, modes, values, fields, stream);
    }

    template <class Real>
    void DenseTransform<Real>::analyze(const double *values, double *modes, const BatchItems &fields, char *,
                                       cudaStream_t stream) const
    {
        launch(Product::Analysis, values, modes, fields, stream);
    }

    template <class Real>
    void DenseTransform<Real>::projectViews(const double *modes, double *local, const BatchItems &fields, char *,
                                            cudaStream_t stream) const
    {
        launch(Product::ViewProjection, modes, local, fields, stream);
    }

    template <class Real>
    void DenseTransform<Real>::productInFloat(Product product, const float *in, float *out, const BatchItems &fields,
                                              cudaStream_t stream) const
    {
        launch(product, in, out, fields, stream);
    }

    template <class Real>
    DenseProductTables DenseTransform<Real>::get_dense_tables() const
    {
        const ProductReal real = std::is_same_v<Real, double>        ? ProductReal::Double
                                 : std::is_same_v<Real, DoubleFloat> ? ProductReal::DoubleFloat
                                                                     : ProductReal::Float;
        return {shape_.stages, shape_.view_modes, real, synthesis_.data(), analysis_.data(), view_modes_.data()};
    }

    template class DenseTransform<double>;
    template class DenseTransform<DoubleFloat>;
    template class DenseTransform<float>;
} // namespace sre::legendre
