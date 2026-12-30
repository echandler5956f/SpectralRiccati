#pragma once

#include "sre/runtime/host_device.hpp"

#include <cmath>

namespace sre::quadrotor
{
    // Templating the dual-quaternion dynamics and tracking residual over Jet<D> yields exact stage Jacobians without
    // hand-derived derivatives.
    template <int D>
    struct Jet
    {
        double a;
        double d[D];

        SRE_HD Jet(double value = 0.0) : a(value)
        {
            for (int k = 0; k < D; ++k) d[k] = 0.0;
        }
        SRE_HD static Jet variable(double value, int direction)
        {
            Jet jet(value);
            jet.d[direction] = 1.0;
            return jet;
        }
    };

    template <class T>
    SRE_HD double value(T x)
    {
        return double(x);
    }
    template <int D>
    SRE_HD double value(const Jet<D> &x)
    {
        return x.a;
    }

    template <int D>
    SRE_HD Jet<D> compose(const Jet<D> &x, double f, double df)
    {
        Jet<D> out(f);
        for (int k = 0; k < D; ++k) out.d[k] = df * x.d[k];
        return out;
    }

    template <int D>
    SRE_HD Jet<D> operator+(const Jet<D> &x, const Jet<D> &y)
    {
        Jet<D> out(x.a + y.a);
        for (int k = 0; k < D; ++k) out.d[k] = x.d[k] + y.d[k];
        return out;
    }
    template <int D>
    SRE_HD Jet<D> operator-(const Jet<D> &x, const Jet<D> &y)
    {
        Jet<D> out(x.a - y.a);
        for (int k = 0; k < D; ++k) out.d[k] = x.d[k] - y.d[k];
        return out;
    }
    template <int D>
    SRE_HD Jet<D> operator-(const Jet<D> &x)
    {
        return compose(x, -x.a, -1.0);
    }
    template <int D>
    SRE_HD Jet<D> operator*(const Jet<D> &x, const Jet<D> &y)
    {
        Jet<D> out(x.a * y.a);
        for (int k = 0; k < D; ++k) out.d[k] = x.d[k] * y.a + x.a * y.d[k];
        return out;
    }
    template <int D>
    SRE_HD Jet<D> operator/(const Jet<D> &x, const Jet<D> &y)
    {
        const double inverse = 1.0 / y.a, quotient = x.a * inverse;
        Jet<D> out(quotient);
        for (int k = 0; k < D; ++k) out.d[k] = (x.d[k] - quotient * y.d[k]) * inverse;
        return out;
    }
    template <int D>
    SRE_HD Jet<D> operator+(const Jet<D> &x, double y)
    {
        return compose(x, x.a + y, 1.0);
    }
    template <int D>
    SRE_HD Jet<D> operator+(double x, const Jet<D> &y)
    {
        return y + x;
    }
    template <int D>
    SRE_HD Jet<D> operator-(const Jet<D> &x, double y)
    {
        return compose(x, x.a - y, 1.0);
    }
    template <int D>
    SRE_HD Jet<D> operator-(double x, const Jet<D> &y)
    {
        return compose(y, x - y.a, -1.0);
    }
    template <int D>
    SRE_HD Jet<D> operator*(const Jet<D> &x, double y)
    {
        return compose(x, x.a * y, y);
    }
    template <int D>
    SRE_HD Jet<D> operator*(double x, const Jet<D> &y)
    {
        return y * x;
    }
    template <int D>
    SRE_HD Jet<D> operator/(const Jet<D> &x, double y)
    {
        return x * (1.0 / y);
    }
    template <int D>
    SRE_HD Jet<D> operator/(double x, const Jet<D> &y)
    {
        const double quotient = x / y.a;
        return compose(y, quotient, -quotient / y.a);
    }
    template <int D>
    SRE_HD Jet<D> sqrt(const Jet<D> &x)
    {
        const double root = ::sqrt(x.a);
        return compose(x, root, 0.5 / root);
    }
    template <int D>
    SRE_HD Jet<D> sin(const Jet<D> &x)
    {
        return compose(x, ::sin(x.a), ::cos(x.a));
    }
    template <int D>
    SRE_HD Jet<D> cos(const Jet<D> &x)
    {
        return compose(x, ::cos(x.a), -::sin(x.a));
    }
    template <int D>
    SRE_HD Jet<D> atan2(const Jet<D> &y, const Jet<D> &x)
    {
        const double inverse = 1.0 / (x.a * x.a + y.a * y.a);
        Jet<D> out(::atan2(y.a, x.a));
        for (int k = 0; k < D; ++k) out.d[k] = (x.a * y.d[k] - y.a * x.d[k]) * inverse;
        return out;
    }
    template <int D>
    SRE_HD Jet<D> fabs(const Jet<D> &x)
    {
        return compose(x, ::fabs(x.a), x.a < 0.0 ? -1.0 : 1.0);
    }
    using ::atan2;
    using ::cos;
    using ::fabs;
    using ::sin;
    using ::sqrt;
} // namespace sre::quadrotor
