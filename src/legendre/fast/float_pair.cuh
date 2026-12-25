#pragma once

#include "fast/float_pair.hpp"

#include "sre/linalg/double_float.hpp"

#include <cuda_runtime.h>

#include <cstring>

namespace sre::legendre
{
    __host__ __device__ inline FloatPair fastTwoSum(float a, float b)
    {
        const float s = a + b;
        return {s, b - (s - a)};
    }

    __host__ __device__ inline FloatPair twoSum(float a, float b)
    {
        const float s = a + b, z = s - a;
        return {s, (a - (s - z)) + (b - z)};
    }

    __host__ __device__ constexpr FloatPair toPair(double x)
    {
        const float hi = static_cast<float>(x);
        return {hi, static_cast<float>(x - static_cast<double>(hi))};
    }

    __device__ inline FloatPair integerPair(long value)
    {
        const float hi = static_cast<float>(value);
        return {hi, static_cast<float>(value - static_cast<long>(hi))};
    }

    // Integer bit extraction splits a double five times faster than hardware FP64 casts. Scaling the low word in two
    // stages avoids premature float underflow of 2^(e - 52) across 26 normal binades down to 2^-100.
    __device__ inline FloatPair splitDouble(double x)
    {
        constexpr int MantissaBits = 52, LowBits = 29, LowShift = 26, FloatBias = 127, DoubleBias = 1023,
                      FloatMantissaBits = 23;
        long bits;
        memcpy(&bits, &x, sizeof(bits));
        const int exponent = static_cast<int>((bits >> MantissaBits) & 0x7ff) - DoubleBias;
        const long mantissa = (bits & ((1L << MantissaBits) - 1)) | (1L << MantissaBits);
        const int top = static_cast<int>((mantissa + (1L << (LowBits - 1))) >> LowBits);
        const int rest = static_cast<int>(mantissa - (static_cast<long>(top) << LowBits));
        const unsigned sign = static_cast<unsigned>(static_cast<unsigned long>(bits) >> 63) << 31;
        const auto powerOfTwo = [sign](int power)
        {
            const unsigned pattern = static_cast<unsigned>(max(power + FloatBias, 0)) << FloatMantissaBits | sign;
            float value;
            memcpy(&value, &pattern, sizeof(value));
            return value;
        };
        return {static_cast<float>(top) * powerOfTwo(exponent - FloatMantissaBits),
                ldexpf(static_cast<float>(rest), -LowShift) * powerOfTwo(exponent - MantissaBits + LowShift)};
    }

    __device__ inline double toDouble(FloatPair x) { return static_cast<double>(x.hi) + static_cast<double>(x.lo); }

    __device__ inline FloatPair multiply(FloatPair a, FloatPair b)
    {
        const float p = double_float::product(a.hi, b.hi), e = fmaf(a.hi, b.hi, -p);
        const float c1 = double_float::product(a.hi, b.lo), f1 = fmaf(a.hi, b.lo, -c1);
        const float c2 = double_float::product(a.lo, b.hi), f2 = fmaf(a.lo, b.hi, -c2);
        const FloatPair s1 = twoSum(e, c1), s2 = twoSum(s1.hi, c2), h = fastTwoSum(p, s2.hi);
        return fastTwoSum(h.hi, h.lo + (s1.lo + s2.lo + (f1 + f2 + a.lo * b.lo)));
    }

    __device__ inline FloatPair quickProduct(FloatPair a, FloatPair b)
    {
        const float p = double_float::product(a.hi, b.hi);
        float e = fmaf(a.hi, b.hi, -p);
        e = fmaf(a.hi, b.lo, e);
        e = fmaf(a.lo, b.hi, e);
        return fastTwoSum(p, e);
    }

    __device__ inline FloatPair add(FloatPair a, FloatPair b)
    {
        const FloatPair s = twoSum(a.hi, b.hi);
        return fastTwoSum(s.hi, s.lo + (a.lo + b.lo));
    }

    __device__ inline FloatPair reciprocal(FloatPair a)
    {
        const float r = 1.0f / a.hi;
        const float p = double_float::product(a.hi, r), e = fmaf(a.hi, r, -p);
        const float d = fmaf(-a.lo, r, (1.0f - p) - e);
        return fastTwoSum(r, r * fmaf(d, d, d));
    }

    __device__ inline FloatPair squareRoot(FloatPair x)
    {
        const float y = sqrtf(x.hi), inverse = 0.5f / y;
        const float p = double_float::product(y, y), e = fmaf(y, y, -p);
        const FloatPair first = fastTwoSum(y, ((x.hi - p) - e + x.lo) * inverse);
        const FloatPair square = multiply(first, first);
        return fastTwoSum(first.hi, first.lo + ((x.hi - square.hi) + (x.lo - square.lo)) * inverse);
    }

    // A two-word accumulator drifts by O(2^-48 sqrt(n)), reaching 1e-14 across one leaf's near field. Keeping a second
    // error-free twoSum word mid captures rounding residuals past bit 48 so sums stay within 3e-15 to 5e-15 up to
    // s = 2^23.
    struct PairSum
    {
        float hi;
        float mid;
        float lo;
    };

    __device__ inline void accumulate(PairSum &sum, FloatPair a, FloatPair b)
    {
        const float p = double_float::product(a.hi, b.hi);
        float e = fmaf(a.hi, b.hi, -p);
        e = fmaf(a.hi, b.lo, e);
        e = fmaf(a.lo, b.hi, e);
        const FloatPair s = twoSum(sum.hi, p), q = twoSum(s.lo, e), t = twoSum(sum.mid, q.hi);
        sum.hi = s.hi;
        sum.mid = t.hi;
        sum.lo += q.lo + t.lo;
    }

    __device__ inline FloatPair total(PairSum sum)
    {
        const FloatPair s = twoSum(sum.hi, sum.mid);
        return fastTwoSum(s.hi, s.lo + sum.lo);
    }
    __device__ inline FloatPair total(PairSum a, PairSum b)
    {
        const FloatPair s = twoSum(a.hi, b.hi), m = twoSum(a.mid, b.mid), t = twoSum(s.lo, m.hi);
        const FloatPair u = fastTwoSum(s.hi, t.hi);
        return fastTwoSum(u.hi, u.lo + (t.lo + m.lo + (a.lo + b.lo)));
    }
} // namespace sre::legendre
