#pragma once

#include "sre/runtime/host_device.hpp"

#include <bit>
#include <cmath>
#include <type_traits>

namespace sre
{
    namespace double_float
    {
        // On GPUs with throttled FP64 units, hardware float-double casts share the slow FP64 pipeline and would cost
        // as much as double arithmetic itself. Direct bit extraction reproduces IEEE-754 round-to-nearest-even
        // splitting on integer and FP32 pipelines across [2^-74, 2^127), where both hi and the double ULP are normal
        // floats.
        inline constexpr unsigned long long kSign = 1ull << 63;
        inline constexpr int kDoubleBias = 1023, kFloatBias = 127, kMantissaGap = 52 - 23;
        inline constexpr int kLowestExponent = 52 + kDoubleBias - kFloatBias + 1, kHighestExponent = 1149;

        SRE_HD constexpr void splitBits(unsigned long long bits, int exponent, float &hi, float &lo)
        {
            const unsigned long long magnitude = bits & ~kSign, last = (magnitude >> kMantissaGap) & 1;
            const unsigned long long kept = (magnitude + (1ull << (kMantissaGap - 1)) - 1 + last) >> kMantissaGap;
            const unsigned sign = unsigned(bits >> 32) & 0x80000000u;
            hi = std::bit_cast<float>(unsigned(kept - ((unsigned long long)(kDoubleBias - kFloatBias) << 23)) | sign);
            const int remainder = int((long long)magnitude - (long long)(kept << kMantissaGap));
            const float unit = std::bit_cast<float>(unsigned(exponent - 52 - kDoubleBias + kFloatBias) << 23);
            lo = float(sign ? -remainder : remainder) * unit;
        }

        SRE_HD constexpr double widen(float x)
        {
            const unsigned bits = std::bit_cast<unsigned>(x), exponent = bits >> 23 & 0xffu,
                           mantissa = bits & 0x7fffffu;
            if (exponent == 0xffu || (exponent == 0 && mantissa != 0)) return double(x);
            if (exponent == 0) return std::bit_cast<double>((unsigned long long)bits << 32);
            return std::bit_cast<double>((unsigned long long)(bits & 0x80000000u) << 32 |
                                         (unsigned long long)(exponent + kDoubleBias - kFloatBias) << 52 |
                                         (unsigned long long)mantissa << kMantissaGap);
        }
    } // namespace double_float

    // DoubleFloat represents an extended-precision scalar as an unevaluated sum hi + lo of two non-overlapping floats.
    // This ~48-bit representation retains near-double accuracy inside dense Riccati and Krylov algebra at FP32 speed.
    struct DoubleFloat
    {
        float hi = 0.0f, lo = 0.0f;

        constexpr DoubleFloat() = default;
        SRE_HD constexpr DoubleFloat(double x)
        {
            const unsigned long long bits = std::bit_cast<unsigned long long>(x);
            const int exponent = int(bits >> 52 & 0x7ffu);
            if (exponent >= double_float::kLowestExponent && exponent <= double_float::kHighestExponent)
                double_float::splitBits(bits, exponent, hi, lo);
            else if ((bits & ~double_float::kSign) == 0) hi = std::bit_cast<float>(unsigned(bits >> 32));
            else
            {
                hi = float(x);
                lo = float(x - double(hi));
            }
        }
        SRE_HD constexpr explicit operator double() const { return double_float::widen(hi) + double_float::widen(lo); }

        SRE_HD static constexpr DoubleFloat fromParts(float hi, float lo)
        {
            DoubleFloat x;
            x.hi = hi;
            x.lo = lo;
            return x;
        }
    };

    namespace double_float
    {
        // Explicit round-to-nearest multiplication prevents FMA contraction so fmaf(a, b, -p) recovers the residual.
        SRE_HD float product(float a, float b)
        {
#ifdef __CUDA_ARCH__
            return __fmul_rn(a, b);
#else
            return a * b;
#endif
        }
        SRE_HD DoubleFloat fastTwoSum(float a, float b)
        {
            const float s = a + b;
            return DoubleFloat::fromParts(s, b - (s - a));
        }
        SRE_HD DoubleFloat twoSum(float a, float b)
        {
            const float s = a + b, z = s - a;
            return DoubleFloat::fromParts(s, (a - (s - z)) + (b - z));
        }
    } // namespace double_float

    SRE_HD DoubleFloat operator-(DoubleFloat a) { return DoubleFloat::fromParts(-a.hi, -a.lo); }

    SRE_HD DoubleFloat operator+(DoubleFloat a, DoubleFloat b)
    {
        const DoubleFloat s = double_float::twoSum(a.hi, b.hi);
        return double_float::fastTwoSum(s.hi, s.lo + (a.lo + b.lo));
    }

    SRE_HD DoubleFloat operator-(DoubleFloat a, DoubleFloat b) { return a + (-b); }

    SRE_HD DoubleFloat operator*(DoubleFloat a, DoubleFloat b)
    {
        const float p = double_float::product(a.hi, b.hi);
        float e = fmaf(a.hi, b.hi, -p);
        e = fmaf(a.hi, b.lo, e);
        e = fmaf(a.lo, b.hi, e);
        return double_float::fastTwoSum(p, e);
    }

    SRE_HD DoubleFloat multiplyAdd(DoubleFloat a, DoubleFloat b, DoubleFloat c)
    {
        const float p = double_float::product(a.hi, b.hi);
        float e = fmaf(a.hi, b.hi, -p);
        e = fmaf(a.hi, b.lo, e);
        e = fmaf(a.lo, b.hi, e);
        const DoubleFloat s = double_float::twoSum(p, c.hi);
        return double_float::fastTwoSum(s.hi, s.lo + (e + c.lo));
    }
    SRE_HD float multiplyAdd(float a, float b, float c) { return fmaf(a, b, c); }
    SRE_HD double multiplyAdd(double a, double b, double c) { return fma(a, b, c); }

    SRE_HD DoubleFloat operator/(DoubleFloat a, DoubleFloat b)
    {
        const float q = a.hi / b.hi;
        const DoubleFloat r = a - b * DoubleFloat::fromParts(q, 0.0f);
        return double_float::fastTwoSum(q, r.hi / b.hi);
    }

    SRE_HD DoubleFloat &operator+=(DoubleFloat &a, DoubleFloat b) { return a = a + b; }
    SRE_HD DoubleFloat &operator-=(DoubleFloat &a, DoubleFloat b) { return a = a - b; }
    SRE_HD DoubleFloat &operator*=(DoubleFloat &a, DoubleFloat b) { return a = a * b; }
    SRE_HD DoubleFloat &operator/=(DoubleFloat &a, DoubleFloat b) { return a = a / b; }

    SRE_HD bool operator<(DoubleFloat a, DoubleFloat b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
    SRE_HD bool operator>(DoubleFloat a, DoubleFloat b) { return b < a; }
    SRE_HD bool operator<=(DoubleFloat a, DoubleFloat b) { return !(b < a); }
    SRE_HD bool operator>=(DoubleFloat a, DoubleFloat b) { return !(a < b); }
    SRE_HD bool operator==(DoubleFloat a, DoubleFloat b) { return a.hi == b.hi && a.lo == b.lo; }
    SRE_HD bool operator!=(DoubleFloat a, DoubleFloat b) { return !(a == b); }

    SRE_HD DoubleFloat reciprocal(DoubleFloat x) { return DoubleFloat(1.0) / x; }

    // Persistent device fields store DoubleFloat iterates as IEEE-754 double and expand to float pairs in registers.
    template <class Real>
    using FieldReal = std::conditional_t<std::is_same_v<Real, DoubleFloat>, double, Real>;
} // namespace sre
