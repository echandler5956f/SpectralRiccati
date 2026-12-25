#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    // Packing contiguous scalars into 16-byte aligned packets issues widest single-instruction loads in bandwidth-bound
    // matrix and field kernels.
    inline constexpr int kWidestLoad = 16;
    template <class Real>
    inline constexpr int WidestRun = kWidestLoad / int(sizeof(Real));

    template <class Real>
    constexpr int alignedRun(int granule)
    {
        int run = WidestRun<Real>;
        while (granule % run != 0) run /= 2;
        return run;
    }

    template <int Run, class Real>
    struct alignas(Run * sizeof(Real)) EntryRun
    {
        Real v[Run];
    };

    template <int Run, class Real>
    SRE_HD EntryRun<Run, Real> loadRun(const Real *p)
    {
        return *reinterpret_cast<const EntryRun<Run, Real> *>(p);
    }
    template <int Run, class Real>
    SRE_HD void storeRun(Real *p, const EntryRun<Run, Real> &run)
    {
        *reinterpret_cast<EntryRun<Run, Real> *>(p) = run;
    }

    template <int Run, class Real>
    SRE_HD EntryRun<Run, Real> operator+(EntryRun<Run, Real> x, const EntryRun<Run, Real> &y)
    {
#pragma unroll
        for (int u = 0; u < Run; ++u) x.v[u] += y.v[u];
        return x;
    }
    template <int Run, class Real>
    SRE_HD EntryRun<Run, Real> operator-(EntryRun<Run, Real> x, const EntryRun<Run, Real> &y)
    {
#pragma unroll
        for (int u = 0; u < Run; ++u) x.v[u] -= y.v[u];
        return x;
    }
    template <int Run, class Real>
    SRE_HD EntryRun<Run, Real> operator*(Real a, EntryRun<Run, Real> x)
    {
#pragma unroll
        for (int u = 0; u < Run; ++u) x.v[u] *= a;
        return x;
    }
    template <int Run, class Real>
    SRE_HD EntryRun<Run, Real> scaledAdd(Real a, const EntryRun<Run, Real> &x, EntryRun<Run, Real> y)
    {
#pragma unroll
        for (int u = 0; u < Run; ++u) y.v[u] += a * x.v[u];
        return y;
    }
    template <int Run, class Real>
    SRE_HD Real dot(const EntryRun<Run, Real> &x, const EntryRun<Run, Real> &y)
    {
        Real sum = x.v[0] * y.v[0];
#pragma unroll
        for (int u = 1; u < Run; ++u) sum += x.v[u] * y.v[u];
        return sum;
    }
} // namespace sre
