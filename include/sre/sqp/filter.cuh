#pragma once

#include "sre/linalg/packed.hpp"
#include "sre/sqp/sqp_storage.hpp"

namespace sre
{
    // Globalization uses the Waechter-Biegler filter line search over objective J and L^2 dynamics defect C.
    // Unlike an l2 merit function, the filter accepts full Newton steps when nonlinear curvature transiently raises C
    // alongside a drop in J. That relaxation prevents Maratos rejections on aggressive maneuvers.
    // Small defects satisfying the f-type switching test require Armijo decrease on J instead.
    // Exhausting the backtracking budget enters minimum-norm feasibility restoration so early high-defect filter
    // entries cannot stall long-horizon transfers. The parameters below correspond to gamma_theta = gamma_phi, delta,
    // s_phi, s_theta, theta_max, theta_min, and kappa_resto in Waechter and Biegler (2006).
    inline constexpr double kFilterMargin = 1e-5;
    inline constexpr double kSwitchingScale = 1.0, kObjectivePower = 2.3, kDefectPower = 1.1;
    inline constexpr double kDefectCeiling = 1e4, kDefectFloor = 1e-4;
    inline constexpr double kRestorationReduction = 0.9;

    SRE_HD bool filterAdmits(const SqpControl &control, int b, double defect, double objective)
    {
        const double *entries = control.filters + 2L * b * control.history_rows;
        for (int e = 0; e < control.filter_counts[b]; ++e)
            if (defect >= entries[2 * e] && objective >= entries[2 * e + 1]) return false;
        return true;
    }

    SRE_HD void filterAdd(const SqpControl &control, int b, double defect, double objective)
    {
        double *entries = control.filters + 2L * b * control.history_rows;
        int kept = 0;
        for (int e = 0; e < control.filter_counts[b]; ++e)
        {
            if (entries[2 * e] >= defect && entries[2 * e + 1] >= objective) continue;
            entries[2 * kept] = entries[2 * e];
            entries[2 * kept + 1] = entries[2 * e + 1];
            ++kept;
        }
        entries[2 * kept] = defect;
        entries[2 * kept + 1] = objective;
        control.filter_counts[b] = kept + 1;
    }

    template <int N, int M, class K>
    struct RestorationTerminal
    {
        SqpState<N, M, K> state;

        SRE_HD void operator()(int b) const
        {
            if (!state.control.restoring[b]) return;
            const SqpArrays<N, M, K> &a = state.a;
            for (int e = 0; e < TriangleSize<N>; ++e) a.terminal_hessians(b, e) = 0.0;
            for (int c = 0; c < N; ++c)
            {
                a.anchors(b, c) = 0.0;
                a.anchors(b, N + c) = -a.terminal_costates(b, c);
            }
        }
    };
} // namespace sre
