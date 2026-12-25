#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    template <class Real, int Rows, int Cols>
    struct Matrix
    {
        Real entries[Rows * Cols];

        SRE_HD Real &operator()(int r, int c) { return entries[r * Cols + c]; }
        SRE_HD const Real &operator()(int r, int c) const { return entries[r * Cols + c]; }

        SRE_HD static Matrix zero()
        {
            Matrix m;
            for (int e = 0; e < Rows * Cols; ++e) m.entries[e] = Real(0);
            return m;
        }
        SRE_HD static Matrix identity()
        {
            static_assert(Rows == Cols);
            Matrix m = zero();
            for (int d = 0; d < Rows; ++d) m(d, d) = Real(1);
            return m;
        }
    };

    template <class Real, int Size>
    using Square = Matrix<Real, Size, Size>;

    template <class Real, int Size>
    using Vector = Matrix<Real, Size, 1>;

    template <class Real, int R, int K, int C>
    SRE_HD Matrix<Real, R, C> operator*(const Matrix<Real, R, K> &a, const Matrix<Real, K, C> &b)
    {
        Matrix<Real, R, C> out;
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c)
            {
                Real sum = 0;
                for (int k = 0; k < K; ++k) sum += a(r, k) * b(k, c);
                out(r, c) = sum;
            }
        return out;
    }

    template <class Real, int R, int C>
    SRE_HD Matrix<Real, R, C> operator+(Matrix<Real, R, C> a, const Matrix<Real, R, C> &b)
    {
        for (int e = 0; e < R * C; ++e) a.entries[e] += b.entries[e];
        return a;
    }

    template <class Real, int R, int C>
    SRE_HD Matrix<Real, R, C> operator-(Matrix<Real, R, C> a, const Matrix<Real, R, C> &b)
    {
        for (int e = 0; e < R * C; ++e) a.entries[e] -= b.entries[e];
        return a;
    }

    template <class Real, int R, int C>
    SRE_HD Matrix<Real, R, C> operator-(Matrix<Real, R, C> a)
    {
        for (int e = 0; e < R * C; ++e) a.entries[e] = -a.entries[e];
        return a;
    }

    template <class Real, int R, int C>
    SRE_HD Matrix<Real, R, C> operator*(Real scale, Matrix<Real, R, C> a)
    {
        for (int e = 0; e < R * C; ++e) a.entries[e] *= scale;
        return a;
    }

    template <class Real, int R, int C>
    SRE_HD Matrix<Real, C, R> transpose(const Matrix<Real, R, C> &a)
    {
        Matrix<Real, C, R> out;
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) out(c, r) = a(r, c);
        return out;
    }

    template <class Real>
    SRE_HD Real magnitude(Real x)
    {
        return x < Real(0) ? -x : x;
    }

    template <class Real, int R, int C>
    SRE_HD Real maxAbs(const Matrix<Real, R, C> &a)
    {
        Real m = 0;
        for (int e = 0; e < R * C; ++e) m = magnitude(a.entries[e]) > m ? magnitude(a.entries[e]) : m;
        return m;
    }
} // namespace sre
