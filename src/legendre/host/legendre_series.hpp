#pragma once

#include <cmath>

namespace sre::legendre
{
    inline constexpr long double kPi = 3.141592653589793238462643383279502884L;

    // Near c = 0, the standard three-term Legendre recurrence in 2c - 1 loses O(k^2) ULPs to cancellation.
    // Propagating the difference d_k = P_k(1 - 2c) - P_{k-1}(1 - 2c) in y = 2c evaluates the shifted basis of (7)
    // to full relative precision.
    template <class Visit>
    void forEachMode(long double c, int count, Visit visit)
    {
        const long double y = 2.0L * c;
        long double p = 1.0L, d = 0.0L;
        for (int k = 0; k < count; ++k)
        {
            visit(k, (k % 2 ? -1.0L : 1.0L) * std::sqrt(2.0L * k + 1.0L) * p);
            d = k == 0 ? -y : (k * d - (2 * k + 1) * y * p) / (k + 1);
            p += d;
        }
    }
} // namespace sre::legendre
