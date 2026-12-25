#pragma once

#include "sre/sqp/sqp_storage.hpp"

#include <cmath>

namespace sre
{
    // First-order Gauss-Newton models set oversolve_margin to kOversolveMargin to relax inner FGMRES solves near the
    // outer KKT tolerances. Exact Hessian solves keep oversolve_margin at zero because tight Newton steps enlarge the
    // nonlinear basin of attraction.
    inline constexpr double kOversolveMargin = 0.5;

    template <int N, int M, class K>
    struct SolveTolerance
    {
        SqpState<N, M, K> state;
        K *tolerances;

        SRE_HD void operator()(int b) const
        {
            const SqpResults &results = state.control.results;
            const SqpSettings &settings = state.settings;
            const double share = fmin(settings.stationarity_tolerance / results.stationarities[b],
                                      settings.defect_tolerance / results.defects[b]);
            tolerances[b] = K(fmax(settings.krylov_tolerance, settings.oversolve_margin * fmin(share, 1.0)));
        }
    };
} // namespace sre
