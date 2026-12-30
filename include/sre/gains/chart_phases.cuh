#pragma once

#include "sre/mapping/mapping.hpp"
#include "sre/runtime/batch_arrays.hpp"
#include "sre/runtime/host_device.hpp"
#include "sre/team/team_fields.cuh"
#include "sre/team/team_width.hpp"
#include "sre/team/tile_entries.cuh"
#include "sre/team/tile_products.cuh"

namespace sre
{
    // Node i pairs P_i from view i's right endpoint with Sigma_i from view i + 1's left endpoint to form the dual
    // chart X_i = (I + Sigma_i P_i)^{-1} and Y_i = P_i X_i of (35). As noted below (49), for time-varying B_i and R_i
    // we store and interpolate the control-projected numerator -R_i^{-1} (B_i^T Y_i + S_i^T X_i) directly, where
    // adding S_i^T X_i undoes the cross-term shift of Section II-A.
    template <int N, int M, class L>
    struct ChartNodes
    {
        static constexpr int Gain = M * N, F = N * N + Gain;
        int stages;
        StateViewField<N, const L, TriangleSize<N>> value_hessians, filter_covariances;
        ItemField<const double, N * M> control_jacobians, cross_hessians;
        ItemField<const double, M * M> inverse_control_hessians;
        ItemField<double, F> nodal;

        template <int W>
        struct Work
        {
            TeamMatrix<L, N, N, W> hessian, covariance, x, y;
            TeamMatrix<L, N, M, W> control_jacobian, cross_hessian;
            TeamMatrix<L, M, M, W> inverse;
            TeamMatrix<L, M, N, W> projected, gain;
            SRE_HD explicit Work(TeamArena<W> &arena)
                : hessian(arena), covariance(arena), x(arena), y(arena), control_jacobian(arena), cross_hessian(arena),
                  inverse(arena), projected(arena), gain(arena)
            {
            }
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int b, int i, Work<W> &work) const
        {
            const int views = stages + 1;
            const TeamTile<L, N, N, W> hessian = work.hessian.tile(), covariance = work.covariance.tile(),
                                       x = work.x.tile(), y = work.y.tile();
            const TeamTile<L, N, M, W> control_jacobian = work.control_jacobian.tile(),
                                       cross_hessian = work.cross_hessian.tile();
            const TeamTile<L, M, N, W> projected = work.projected.tile(), gain = work.gain.tile();
            const TeamTile<L, M, M, W> inverse = work.inverse.tile();
            teamLoad(team, value_hessians.template at<W>(b, views, i), hessian);
            teamLoad(team, filter_covariances.template at<W>(b, views, i + 1), covariance);
            teamLoad(team, control_jacobians.at(b, stages, i), control_jacobian);
            teamLoad(team, cross_hessians.at(b, stages, i), cross_hessian);
            teamLoad(team, inverse_control_hessians.at(b, stages, i), inverse);
            // Form the bounded entire chart coordinates X_i = (I + Sigma_i P_i)^{-1} and Y_i = P_i X_i from (35).
            teamIdentity(team, x);
            teamAdd(team, x, covariance * hessian);
            teamInverse(team, x);
            teamAssign(team, y, hessian * x);
            // Project Y_i into control space as -R_i^{-1} (B_i^T Y_i + S_i^T X_i), undoing the Section II-A shift.
            teamAssign(team, projected, transpose(control_jacobian) * y);
            teamAdd(team, projected, transpose(cross_hessian) * x);
            teamAssign(team, gain, -(inverse * projected));
            const auto chart = nodal.at(b, stages, i);
            teamStore(team, x, chart.template part<N * N>(0));
            teamStore(team, gain, chart.template part<Gain>(N * N));
        }
    };

    template <int N, int M>
    struct ChartArrays
    {
        static constexpr int Fields = N * N + M * N;
        int stages;
        double *nodal;

        template <class Visit>
        SRE_HD void forEachArray(Visit &&visit)
        {
            visit(nodal, long(Fields) * stages);
        }
    };

    // ChartGains right-divides the interpolated control numerator by X^poly(c) to evaluate K^SRE(c) in (49).
    template <int N, int M>
    struct ChartGains
    {
        static constexpr int Gain = M * N;
        long queries;
        ItemField<const double, ChartArrays<N, M>::Fields> values;
        double *gains;

        template <int W>
        struct Work
        {
            TeamMatrix<double, N, N, W> x;
            TeamMatrix<double, M, N, W> projected;
            SRE_HD explicit Work(TeamArena<W> &arena) : x(arena), projected(arena) {}
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int query, int, Work<W> &work) const
        {
            const auto chart = values.at(0, queries, query);
            teamLoad(team, chart.template part<N * N>(0), work.x.tile());
            teamLoad(team, chart.template part<Gain>(N * N), work.projected.tile());
            teamInverse(team, work.x.tile());
            teamAssign(team, Tile<double, M, N>{gains + long(query) * Gain}, work.projected.tile() * work.x.tile());
        }
    };

    // ChartPhases assembles the time-varying rational HJB gain chart of Section VI-F from the opposing Riccati and
    // Kalman lattice scans. Expressing the gain through the bounded entire coordinates (X_i, Y_i) in (35) and (49)
    // cancels the complex conjugate-point poles of Proposition 1. By Theorems 3 and 4, the rational chart avoids the
    // Bernstein polynomial cap and tracks the continuous HJB gains across the horizon.
    template <int N, int M, class L>
    struct ChartPhases
    {
        static constexpr int W = TeamWidthFor<N, L>;
        const L *value_hessians, *filter_covariances;
        const double *control_jacobians, *cross_hessians, *inverse_control_hessians;
        ChartArrays<N, M> a;

        SRE_HD ChartPhases from(long b) const
        {
            const long views = a.stages + 1, s = a.stages;
            const long hessians = b * StateViewField<N, L, TriangleSize<N>>::size(views);
            return {value_hessians + hessians,
                    filter_covariances + hessians,
                    control_jacobians + b * N * M * s,
                    cross_hessians + b * N * M * s,
                    inverse_control_hessians + b * M * M * s,
                    fromProblem(a, b)};
        }
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void operator()(Map &map) const
        {
            map.template spreadItems<W>(a.stages, ChartNodes<N, M, L>{a.stages,
                                                                      {value_hessians},
                                                                      {filter_covariances},
                                                                      {control_jacobians},
                                                                      {cross_hessians},
                                                                      {inverse_control_hessians},
                                                                      {a.nodal}});
        }
    };
} // namespace sre
