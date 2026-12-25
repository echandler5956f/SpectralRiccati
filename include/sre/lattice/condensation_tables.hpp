#pragma once

#include "sre/banded/candidate_coefficients.hpp"
#include "sre/banded/depth_bound_table.hpp"
#include "sre/runtime/device_buffer.hpp"

namespace sre
{
    template <class Real>
    class CondensationTables
    {
    public:
        CondensationTables(int rho, int depth)
            : coefficients_(candidateCoefficients<Real>(rho, depth)), bounds_(depthBoundTable({{rho, depth}}))
        {
        }

        const Real *get_coefficients() const { return coefficients_.data(); }
        const float *get_bounds() const { return bounds_.data(); }

    private:
        DeviceBuffer<Real> coefficients_;
        DeviceBuffer<float> bounds_;
    };
} // namespace sre
