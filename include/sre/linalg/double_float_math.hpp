#pragma once

#include "sre/linalg/double_float.hpp"

#include <cmath>

namespace sre
{
    namespace double_float
    {
        // Three-float splits of pi/2 and ln(2) make each product k * part exact in DoubleFloat so argument reduction
        // subtracts k * c without cancellation.
        struct ThreeFloats
        {
            float high, middle, low;
        };
        SRE_HD constexpr ThreeFloats halfPi() { return {0x1.921fb6p+0f, -0x1.777a5cp-25f, -0x1.ee59dap-50f}; }
        SRE_HD constexpr ThreeFloats log2() { return {0x1.62e430p-1f, -0x1.05c610p-29f, -0x1.950d88p-54f}; }
        inline constexpr float kTwoOverPi = 0x1.45f306p-1f;
        inline constexpr float kLog2E = 0x1.715476p+0f;
        inline constexpr float kExpRange = 87.0f;
        inline constexpr float kHalfLog2 = 0x1.62e430p-2f;

        SRE_HD DoubleFloat reduce(DoubleFloat a, float k, ThreeFloats c)
        {
            const DoubleFloat multiple = DoubleFloat::fromParts(k, 0.0f);
            for (float part : {c.high, c.middle, c.low}) a = a - multiple * DoubleFloat::fromParts(part, 0.0f);
            return a;
        }

        template <int Count>
        SRE_HD DoubleFloat horner(const DoubleFloat (&c)[Count], DoubleFloat x)
        {
            DoubleFloat sum = c[Count - 1];
#pragma unroll
            for (int k = Count - 2; k >= 0; --k) sum = multiplyAdd(sum, x, c[k]);
            return sum;
        }

        SRE_HD void reducedSineCosine(DoubleFloat r, DoubleFloat &sine, DoubleFloat &cosine)
        {
            constexpr DoubleFloat kSine[] = {1.0,
                                             -1.0 / 6.0,
                                             1.0 / 120.0,
                                             -1.0 / 5040.0,
                                             1.0 / 362880.0,
                                             -1.0 / 39916800.0,
                                             1.0 / 6227020800.0,
                                             -1.0 / 1307674368000.0};
            constexpr DoubleFloat kCosine[] = {1.0,
                                               -1.0 / 2.0,
                                               1.0 / 24.0,
                                               -1.0 / 720.0,
                                               1.0 / 40320.0,
                                               -1.0 / 3628800.0,
                                               1.0 / 479001600.0,
                                               -1.0 / 87178291200.0,
                                               1.0 / 20922789888000.0};
            const DoubleFloat square = r * r;
            sine = r * horner(kSine, square);
            cosine = horner(kCosine, square);
        }

        SRE_HD void sineCosine(DoubleFloat a, DoubleFloat &sine, DoubleFloat &cosine)
        {
            const float k = rintf(a.hi * kTwoOverPi);
            DoubleFloat s, c;
            reducedSineCosine(reduce(a, k, halfPi()), s, c);
            switch (int(k) & 3)
            {
            case 0:
                sine = s, cosine = c;
                break;
            case 1:
                sine = c, cosine = -s;
                break;
            case 2:
                sine = -s, cosine = -c;
                break;
            default:
                sine = -c, cosine = s;
                break;
            }
        }
    } // namespace double_float

    SRE_HD DoubleFloat sqrt(DoubleFloat a)
    {
        const float root = sqrtf(a.hi);
        if (!(a.hi > 0.0f)) return DoubleFloat::fromParts(root, 0.0f);
        const DoubleFloat residual = a - DoubleFloat::fromParts(root, 0.0f) * DoubleFloat::fromParts(root, 0.0f);
        return double_float::fastTwoSum(root, residual.hi / (2.0f * root));
    }

    SRE_HD DoubleFloat exp(DoubleFloat a)
    {
        constexpr DoubleFloat kInverseFactorial[] = {1.0,
                                                     1.0,
                                                     1.0 / 2.0,
                                                     1.0 / 6.0,
                                                     1.0 / 24.0,
                                                     1.0 / 120.0,
                                                     1.0 / 720.0,
                                                     1.0 / 5040.0,
                                                     1.0 / 40320.0,
                                                     1.0 / 362880.0,
                                                     1.0 / 3628800.0,
                                                     1.0 / 39916800.0,
                                                     1.0 / 479001600.0};
        if (fabsf(a.hi) > double_float::kExpRange) return DoubleFloat::fromParts(expf(a.hi), 0.0f);
        const float k = rintf(a.hi * double_float::kLog2E);
        const DoubleFloat power =
            double_float::horner(kInverseFactorial, double_float::reduce(a, k, double_float::log2()));
        return DoubleFloat::fromParts(ldexpf(power.hi, int(k)), ldexpf(power.lo, int(k)));
    }

    SRE_HD DoubleFloat expm1(DoubleFloat a)
    {
        constexpr DoubleFloat kShiftedInverseFactorial[] = {1.0,
                                                            1.0 / 2.0,
                                                            1.0 / 6.0,
                                                            1.0 / 24.0,
                                                            1.0 / 120.0,
                                                            1.0 / 720.0,
                                                            1.0 / 5040.0,
                                                            1.0 / 40320.0,
                                                            1.0 / 362880.0,
                                                            1.0 / 3628800.0,
                                                            1.0 / 39916800.0,
                                                            1.0 / 479001600.0,
                                                            1.0 / 6227020800.0};
        if (fabsf(a.hi) > double_float::kHalfLog2) return exp(a) - DoubleFloat(1.0);
        return a * double_float::horner(kShiftedInverseFactorial, a);
    }

    // Near zero, expm1 preserves low-order digits that 1 + a would otherwise round away.
    SRE_HD DoubleFloat log1p(DoubleFloat a)
    {
        const DoubleFloat estimate = DoubleFloat::fromParts(log1pf(a.hi), 0.0f), growth = expm1(estimate);
        return estimate - (growth - a) / (growth + DoubleFloat(1.0));
    }

    SRE_HD DoubleFloat sin(DoubleFloat a)
    {
        DoubleFloat sine, cosine;
        double_float::sineCosine(a, sine, cosine);
        return sine;
    }

    SRE_HD DoubleFloat cos(DoubleFloat a)
    {
        DoubleFloat sine, cosine;
        double_float::sineCosine(a, sine, cosine);
        return cosine;
    }

    SRE_HD DoubleFloat atan2(DoubleFloat y, DoubleFloat x)
    {
        const DoubleFloat angle = DoubleFloat::fromParts(atan2f(y.hi, x.hi), 0.0f);
        DoubleFloat sine, cosine;
        double_float::sineCosine(angle, sine, cosine);
        const DoubleFloat slope = x * cosine + y * sine;
        if (slope.hi == 0.0f) return angle;
        return angle - (x * sine - y * cosine) / slope;
    }

    // Unqualified <cmath> overloads in namespace sre let templated dynamics models evaluate uniformly across float,
    // double, and DoubleFloat.
    using ::atan2;
    using ::cos;
    using ::exp;
    using ::expm1;
    using ::log1p;
    using ::sin;
    using ::sqrt;
} // namespace sre
