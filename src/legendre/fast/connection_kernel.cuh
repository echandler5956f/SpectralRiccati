#pragma once

#include "fast/connection_tree.cuh"
#include "fast/float_pair.cuh"

#include <cuda_runtime.h>

namespace sre::legendre
{
    inline constexpr FloatPair kTwoOverPi = toPair(0.63661977236758134308);

    // Outside LambdaTableSize every argument satisfies z >= 32, where the seven-term reciprocal asymptotic series for
    // Lambda(z) truncates below 2e-16 and its z^-4 tail fits in single precision.
    __device__ inline FloatPair lambdaSeries(FloatPair z)
    {
        const FloatPair r = reciprocal(z);
        const float tail =
            r.hi * (-21.0f / 32768.0f +
                    r.hi * (-399.0f / 262144.0f + r.hi * (869.0f / 4194304.0f + r.hi * (39325.0f / 33554432.0f))));
        FloatPair series = fastTwoSum(5.0f / 1024.0f, tail);
        series = add(quickProduct(series, r), {1.0f / 128.0f, 0.0f});
        series = add(quickProduct(series, r), {-1.0f / 8.0f, 0.0f});
        series = add(quickProduct(series, r), {1.0f, 0.0f});
        return multiply(series, squareRoot(r));
    }

    // Folding 2 / pi into the Legendre-side factor reduces the Chebyshev endpoint weight to an exact halving at n = 0,
    // avoiding an extra rounding step where alternating transpose terms cancel.
    __device__ inline FloatPair legendreScale(long k)
    {
        const FloatPair scale = multiply(squareRoot(integerPair(2 * k + 1)), kTwoOverPi);
        return k % 2 ? FloatPair{-scale.hi, -scale.lo} : scale;
    }
    struct ModeScale
    {
        FloatPair factor;
        bool exact;
    };
    // Exact power-of-two pre-scaling shifts transpose sources out of float subnormal range when quadrature weights and
    // far-field sums each decay as s^{-1/2}.
    __device__ inline int transposeShift(const ConnectionTree &tree)
    {
        constexpr int LeafBits = 6;
        return tree.reversed ? tree.levels + LeafBits : 0;
    }
    __device__ inline ModeScale modeScale(const ConnectionTree &tree, bool source, long mode)
    {
        const int shift = transposeShift(tree);
        if (tree.reversed == source) return {{ldexpf(mode == 0 ? 0.5f : 1.0f, shift), 0.0f}, true};
        const FloatPair scale = legendreScale(mode);
        return {{ldexpf(scale.hi, -shift), ldexpf(scale.lo, -shift)}, false};
    }
    __device__ inline FloatPair scaled(FloatPair value, ModeScale scale)
    {
        return scale.exact ? FloatPair{scale.factor.hi * value.hi, scale.factor.hi * value.lo}
                           : multiply(value, scale.factor);
    }

    template <int Count>
    __device__ inline void loadPairs(const FloatPair *pairs, FloatPair *values)
    {
        if constexpr (Count == 1) values[0] = pairs[0];
        else
        {
            const float4 *words = reinterpret_cast<const float4 *>(pairs);
#pragma unroll
            for (int i = 0; i < Count / 2; ++i)
            {
                const float4 word = words[i];
                values[2 * i] = {word.x, word.y};
                values[2 * i + 1] = {word.z, word.w};
            }
        }
    }

    struct TranslationPlanes
    {
        float *kernel_hi;
        float *kernel_lo;
        float *moment_hi;
        float *moment_lo;
    };

    inline constexpr int TranslationEntries = ConnectionOrder * ConnectionOrder;

    __device__ inline bool inInteractionList(int level, long box, int separation)
    {
        return box + separation < (1L << level) && !(separation == 3 && box % 2 == 1);
    }

    __device__ inline void stageTranslation(const ConnectionTree &tree, int parity, int level, long box, int separation,
                                            const FloatPair *points, const FloatPair *level_factors,
                                            const double *moments, int fields, TranslationPlanes planes)
    {
        const long width = static_cast<long>(tree.leaf) << (tree.levels - level);
        const FloatPair center = integerPair(pairArgument(tree, parity, (2 * box + separation + 1) * width - 1));
        const FloatPair slope = {(tree.reversed ? -0.5f : 0.5f) * static_cast<float>(width), 0.0f};
        for (int e = threadIdx.x; e < TranslationEntries; e += blockDim.x)
        {
            const FloatPair point_sum = add(points[e / ConnectionOrder], points[e % ConnectionOrder]);
            const FloatPair entry = multiply(level_factors[(separation - 2) * TranslationEntries + e],
                                             lambdaSeries(add(center, multiply(point_sum, slope))));
            planes.kernel_hi[e] = entry.hi;
            planes.kernel_lo[e] = entry.lo;
        }
        for (int e = threadIdx.x; e < ConnectionOrder * fields; e += blockDim.x)
        {
            const FloatPair moment = splitDouble(moments[e]);
            planes.moment_hi[e] = moment.hi;
            planes.moment_lo[e] = moment.lo;
        }
    }

    __device__ inline FloatPair translated(TranslationPlanes planes, int a, int field, int fields)
    {
        PairSum sum = {};
        for (int b = 0; b < ConnectionOrder; ++b)
            accumulate(sum, {planes.kernel_hi[a * ConnectionOrder + b], planes.kernel_lo[a * ConnectionOrder + b]},
                       {planes.moment_hi[b * fields + field], planes.moment_lo[b * fields + field]});
        return total(sum);
    }

    __device__ inline const FloatPair *levelFactors(const FloatPair *difference_factors, int level)
    {
        return difference_factors + static_cast<long>(level - 2) * 2 * TranslationEntries;
    }

    __device__ inline double fromParent(const double *child_interpolation, int child, const double *parent, int a,
                                        int field, int fields)
    {
        double sum = 0.0;
        for (int b = 0; b < ConnectionOrder; ++b)
            sum = fma(child_interpolation[(child * ConnectionOrder + b) * ConnectionOrder + a],
                      parent[b * fields + field], sum);
        return sum;
    }
} // namespace sre::legendre
