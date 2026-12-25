#include "fast/connection.hpp"

#include "fast/connection_passes.hpp"
#include "fast/connection_tables.hpp"
#include "sre/runtime/cuda_check.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace sre::legendre
{
    namespace
    {
        std::vector<FloatPair> toPairs(const std::vector<long double> &values)
        {
            std::vector<FloatPair> pairs(values.size());
            for (std::size_t i = 0; i < values.size(); ++i)
            {
                const float hi = static_cast<float>(values[i]);
                pairs[i] = {hi, static_cast<float>(values[i] - hi)};
            }
            return pairs;
        }

        template <class T, class Host>
        DeviceBuffer<T> uploaded(const Host &host)
        {
            const std::vector<T> values(host.begin(), host.end());
            DeviceBuffer<T> device(values.size());
            device.upload(values);
            return device;
        }

        constexpr std::size_t BoxValues = static_cast<std::size_t>(2) * ConnectionOrder * ChunkFields;
    } // namespace

    Connection::Connection(int modes)
    {
        const long half = (modes + 1) / 2;
        int levels = 2;
        while (((half + (1L << levels) - 1) >> levels) > MaxLeaf) ++levels;
        tree_ = {modes, levels, static_cast<int>((half + (1L << levels) - 1) >> levels), false};
        lambda_ = uploaded<FloatPair>(toPairs(lambdaAtIntegers(LambdaTableSize)));
        points_ = uploaded<FloatPair>(toPairs(chebyshevPoints(ConnectionOrder)));
        difference_factors_ =
            uploaded<FloatPair>(toPairs(levelDifferenceFactors(ConnectionOrder, tree_.leaf, tree_.levels)));
        leaf_interpolation_ = uploaded<FloatPair>(toPairs(leafInterpolation(ConnectionOrder, tree_.leaf, MaxLeaf)));
        child_interpolation_ = uploaded<double>(childInterpolation(ConnectionOrder));
        int device = 0;
        SRE_CUDA(cudaGetDevice(&device));
        cudaDeviceProp properties{};
        SRE_CUDA(cudaGetDeviceProperties(&properties, device));
        processors_ = properties.multiProcessorCount;
    }

    void Connection::transform(bool reversed, StridedFields<const double> in, StridedFields<double> out,
                               const FieldChunk &chunk, double *expansions, cudaStream_t stream) const
    {
        ConnectionTree tree = tree_;
        tree.reversed = reversed;
        for (int first = 0; first < chunk.count; first += ChunkFields)
        {
            const int count = std::min(ChunkFields, chunk.count - first);
            const ConnectionPass pass = {tree,
                                         {in.data + first * in.pitch, in.pitch, in.stride},
                                         {out.data + first * out.pitch, out.pitch, out.stride},
                                         {chunk.call, chunk.first + first, count},
                                         leafLanes(count, tree.levels, processors_),
                                         lambda_.data(),
                                         points_.data(),
                                         difference_factors_.data(),
                                         leaf_interpolation_.data(),
                                         child_interpolation_.data(),
                                         expansions,
                                         expansions + BoxValues * tree.multipoleBoxes()};
            launchLeafMoments(pass, stream);
            launchUpward(pass, stream);
            launchDownward(pass, stream);
            launchLeafEvaluate(pass, stream);
        }
    }

    void Connection::toChebyshev(StridedFields<const double> legendre, StridedFields<double> chebyshev, int fields,
                                 double *expansions, cudaStream_t stream) const
    {
        transform(false, legendre, chebyshev, wholeChunk(fields), expansions, stream);
    }

    void Connection::fromChebyshev(StridedFields<const double> chebyshev, StridedFields<double> legendre,
                                   const FieldChunk &chunk, double *expansions, cudaStream_t stream) const
    {
        transform(true, chebyshev, legendre, chunk, expansions, stream);
    }

    std::size_t Connection::get_expansion_count() const
    {
        return BoxValues * (tree_.multipoleBoxes() + tree_.localBoxes());
    }

    std::size_t Connection::get_device_bytes() const
    {
        return sizeof(double) * child_interpolation_.size() +
               sizeof(FloatPair) *
                   (lambda_.size() + points_.size() + difference_factors_.size() + leaf_interpolation_.size());
    }
} // namespace sre::legendre
