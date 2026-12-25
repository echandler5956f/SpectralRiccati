#pragma once

#include <boost/multiprecision/float128.hpp>
#include <boost/numeric/odeint.hpp>

namespace shooting
{
    using Quad = boost::multiprecision::float128;
} // namespace shooting

// This trait specialization makes Boost.Odeint treat float128 as an atomic scalar instead of recursing into
// expression templates.
namespace boost::numeric::odeint::detail
{
    template <>
    struct extract_value_type<shooting::Quad, void>
    {
        using type = shooting::Quad;
    };
} // namespace boost::numeric::odeint::detail
