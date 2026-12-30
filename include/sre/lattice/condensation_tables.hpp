#pragma once

#include "sre/banded/candidate_operators.hpp"
#include "sre/banded/depth_bound_table.hpp"
#include "sre/runtime/device_buffer.hpp"

namespace sre
{
    template <class Real>
    class CondensationTables
    {
    public:
        CondensationTables(int rho, int depth)
            : operators_(candidateOperators<Real>(rho, depth)), bounds_(depthBoundTable({{rho, depth}}))
        {
        }

        const Real *get_operators() const { return operators_.data(); }
        const float *get_bounds() const { return bounds_.data(); }

    private:
        DeviceBuffer<Real> operators_;
        DeviceBuffer<float> bounds_;
    };
} // namespace sre
