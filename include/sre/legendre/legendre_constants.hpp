#pragma once

#include "sre/runtime/host_device.hpp"

#include <cmath>

namespace sre
{
    // The coupling weight zeta_k enters both the tridiagonal Legendre integration matrix X in (8) and the Jacobi
    // multiplication matrix J in (41).
    template <class Real>
    SRE_HD Real integrationWeight(int k)
    {
        const Real order = Real(k);
        return Real(0.5) / sqrt(Real(4) * order * order - Real(1));
    }

    // Row k of X in (8) couples the rate modes on either side of k into state mode k.
    template <class Real>
    SRE_HD_PART Real integratedMode(const Real *rates, int k, long stages)
    {
        Real value = k == 0 ? Real(0.5) * rates[0] : integrationWeight<Real>(k) * rates[k - 1];
        if (k + 1 < stages) value -= integrationWeight<Real>(k + 1) * rates[k + 1];
        return value;
    }
} // namespace sre
