#pragma once

#include "sre/runtime/entry_runs.hpp"
#include "sre/runtime/host_device.hpp"

namespace sre
{
    template <class K>
    inline constexpr int FieldRun = WidestRun<K>;
    template <class K>
    using FieldEntries = EntryRun<FieldRun<K>, K>;

    template <class K>
    SRE_HD long fieldRuns(long length)
    {
        return length / FieldRun<K>;
    }
    template <class K>
    SRE_HD FieldEntries<K> fieldRun(const K *x, long length, int b, int q)
    {
        return loadRun<FieldRun<K>>(x + b * length + long(q) * FieldRun<K>);
    }
    template <class K>
    SRE_HD void storeFieldRun(K *x, long length, int b, int q, const FieldEntries<K> &entries)
    {
        storeRun(x + b * length + long(q) * FieldRun<K>, entries);
    }

    template <class K>
    struct ScaleField
    {
        long length;
        const K *scales;
        K *y;

        SRE_HD void operator()(int b, int q) const
        {
            storeFieldRun(y, length, b, q, scales[b] * fieldRun(y, length, b, q));
        }
    };

    template <class K>
    struct ScaledField
    {
        long length;
        const K *scales, *x;
        K *out;

        SRE_HD void operator()(int b, int q) const
        {
            storeFieldRun(out, length, b, q, scales[b] * fieldRun(x, length, b, q));
        }
    };

    template <class K>
    struct SubtractField
    {
        long length;
        const K *x;
        K *y;

        SRE_HD void operator()(int b, int q) const
        {
            storeFieldRun(y, length, b, q, fieldRun(y, length, b, q) - fieldRun(x, length, b, q));
        }
    };

    template <class K>
    struct ReverseDifference
    {
        long length;
        const K *a;
        K *y;

        SRE_HD void operator()(int b, int q) const
        {
            storeFieldRun(y, length, b, q, fieldRun(a, length, b, q) - fieldRun(y, length, b, q));
        }
    };

    template <class K>
    struct Difference
    {
        long length;
        const K *x, *y;
        K *out;

        SRE_HD void operator()(int b, int q) const
        {
            storeFieldRun(out, length, b, q, fieldRun(x, length, b, q) - fieldRun(y, length, b, q));
        }
    };

    template <class K>
    struct Sum
    {
        long length;
        const K *x, *y;
        K *out;

        SRE_HD void operator()(int b, int q) const
        {
            storeFieldRun(out, length, b, q, fieldRun(x, length, b, q) + fieldRun(y, length, b, q));
        }
    };
} // namespace sre
