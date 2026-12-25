#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/linalg/double_float_math.hpp"

#include <cmath>

namespace sre
{
    using ::acos;
    using ::asin;
    using ::atan;
    using ::ceil;
    using ::cosh;
    using ::fabs;
    using ::floor;
    using ::fmax;
    using ::fmin;
    using ::log;
    using ::pow;
    using ::sinh;
    using ::tan;
    using ::tanh;

    // Symbolic problem definitions may emit any elementary function. Functions outside double_float_math.hpp evaluate
    // through FP64 here, since DoubleFloat callbacks run only during backtracking line search.
    SRE_HD DoubleFloat acos(DoubleFloat a) { return ::acos(double(a)); }
    SRE_HD DoubleFloat asin(DoubleFloat a) { return ::asin(double(a)); }
    SRE_HD DoubleFloat atan(DoubleFloat a) { return ::atan(double(a)); }
    SRE_HD DoubleFloat ceil(DoubleFloat a) { return ::ceil(double(a)); }
    SRE_HD DoubleFloat cosh(DoubleFloat a) { return ::cosh(double(a)); }
    SRE_HD DoubleFloat floor(DoubleFloat a) { return ::floor(double(a)); }
    SRE_HD DoubleFloat log(DoubleFloat a) { return ::log(double(a)); }
    SRE_HD DoubleFloat pow(DoubleFloat a, DoubleFloat b) { return ::pow(double(a), double(b)); }
    SRE_HD DoubleFloat sinh(DoubleFloat a) { return ::sinh(double(a)); }
    SRE_HD DoubleFloat tan(DoubleFloat a) { return ::tan(double(a)); }
    SRE_HD DoubleFloat tanh(DoubleFloat a) { return ::tanh(double(a)); }

    SRE_HD DoubleFloat fabs(DoubleFloat a) { return a.hi < 0.0f ? -a : a; }
    SRE_HD DoubleFloat fmax(DoubleFloat a, DoubleFloat b) { return a < b ? b : a; }
    SRE_HD DoubleFloat fmin(DoubleFloat a, DoubleFloat b) { return b < a ? b : a; }

    template <class Real>
    SRE_HD Real sign(Real a)
    {
        return a < Real(0) ? Real(-1) : a > Real(0) ? Real(1) : Real(0);
    }
} // namespace sre
