#pragma once

#include "sre/linalg/field.hpp"
#include "sre/linalg/matrix.hpp"

namespace sre
{
    template <int N>
    inline constexpr int TriangleSize = N * (N + 1) / 2;

    template <int N>
    SRE_HD int packedIndex(int r, int c)
    {
        const int lo = r < c ? r : c, hi = r < c ? c : r;
        return lo * N - lo * (lo - 1) / 2 + (hi - lo);
    }

    template <int N>
    SRE_HD void packedEntry(int t, int &r, int &c)
    {
        r = 0;
        while (t >= N - r) t -= N - r, ++r;
        c = r + t;
    }

    template <class Real, int N>
    SRE_HD void storeSquare(const Square<Real, N> &m, double *field, long stride, long item)
    {
        for (int e = 0; e < N * N; ++e) field[e * stride + item] = double(m.entries[e]);
    }

    template <class Real, int N>
    SRE_HD Square<Real, N> loadSymmetric(const double *field, long stride, long item)
    {
        Square<Real, N> m;
        int t = 0;
        for (int r = 0; r < N; ++r)
            for (int c = r; c < N; ++c, ++t) m(r, c) = m(c, r) = Real(field[t * stride + item]);
        return m;
    }

    template <class Real, int N>
    SRE_HD void storeSymmetric(const Square<Real, N> &m, double *field, long stride, long item)
    {
        int t = 0;
        for (int r = 0; r < N; ++r)
            for (int c = r; c < N; ++c, ++t) field[t * stride + item] = double(m(r, c));
    }

    template <class Real, int Size>
    SRE_HD Vector<Real, Size> loadVector(const double *field, long stride, long item)
    {
        Vector<Real, Size> v;
        for (int e = 0; e < Size; ++e) v.entries[e] = Real(field[e * stride + item]);
        return v;
    }
    template <class Real, class T, int Entries>
    SRE_HD_PART Vector<Real, Entries> loadVector(ItemField<T, Entries> field, long b, long items, long i)
    {
        return loadVector<Real, Entries>(field.data + b * Entries * items, items, i);
    }

    template <class Real, int Size>
    SRE_HD void storeVector(const Vector<Real, Size> &v, double *field, long stride, long item)
    {
        for (int e = 0; e < Size; ++e) field[e * stride + item] = double(v.entries[e]);
    }
} // namespace sre
