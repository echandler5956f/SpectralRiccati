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
    // Node i pairs P_i from view i's right endpoint with Sigma_i from view i + 1's left endpoint.
    // Inverting I + Sigma_i P_i gives the denominator X_i and control-projected numerator G_i of (49). Adding S_i^T X_i
    // to B_i^T Y_i undoes the control shift that eliminates S in Section II-A.
    template <int N, int M, class L, class Real>
    struct ChartNodes
    {
        static constexpr int Gain = M * N, F = N * N + Gain;
        int stages;
        ViewField<const L, TriangleSize<N>> value_hessians, filter_covariances;
        ItemField<const double, N * M> control_jacobians, cross_hessians;
        ItemField<const double, M * M> inverse_control_hessians;
        ItemField<double, F> nodal;

        template <int W>
        struct Work
        {
            TeamMatrix<Real, N, N, W> hessian, covariance, x, y;
            TeamMatrix<Real, N, M, W> control_jacobian, cross_hessian;
            TeamMatrix<Real, M, M, W> inverse;
            TeamMatrix<Real, M, N, W> projected, gain;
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
            const TeamTile<Real, N, N, W> hessian = work.hessian.tile(), covariance = work.covariance.tile(),
                                          x = work.x.tile(), y = work.y.tile();
            const TeamTile<Real, N, M, W> control_jacobian = work.control_jacobian.tile(),
                                          cross_hessian = work.cross_hessian.tile();
            const TeamTile<Real, M, N, W> projected = work.projected.tile(), gain = work.gain.tile();
            const TeamTile<Real, M, M, W> inverse = work.inverse.tile();
            teamLoad(team, value_hessians.template at<W>(b, views, i), hessian);
            teamLoad(team, filter_covariances.template at<W>(b, views, i + 1), covariance);
            teamLoad(team, control_jacobians.at(b, stages, i), control_jacobian);
            teamLoad(team, cross_hessians.at(b, stages, i), cross_hessian);
            teamLoad(team, inverse_control_hessians.at(b, stages, i), inverse);
            teamIdentity(team, x);
            teamAdd(team, x, covariance * hessian);
            teamInverse(team, x);
            teamAssign(team, y, hessian * x);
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

    // ChartGains recovers K(c) = G^poly(c) X^poly(c)^{-1} in (49) at each interpolated query point.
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
    // Kalman lattice scans. Writing the gain in dual-chart coordinates G^poly and X^poly as in (35) and (49) cancels
    // the complex conjugate-point poles of Proposition 1. By Theorems 3 and 4, the rational chart avoids the Bernstein
    // polynomial cap and tracks the continuous HJB gains across the horizon.
    template <int N, int M, class L, class Real = double>
    struct ChartPhases
    {
        static constexpr int W = TeamWidthFor<N, double>;
        const L *value_hessians, *filter_covariances;
        const double *control_jacobians, *cross_hessians, *inverse_control_hessians;
        ChartArrays<N, M> a;

        SRE_HD ChartPhases from(long b) const
        {
            const long views = a.stages + 1, s = a.stages;
            return {value_hessians + b * TriangleSize<N> * views,
                    filter_covariances + b * TriangleSize<N> * views,
                    control_jacobians + b * N * M * s,
                    cross_hessians + b * N * M * s,
                    inverse_control_hessians + b * M * M * s,
                    fromProblem(a, b)};
        }
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void operator()(Map &map) const
        {
            map.template spreadItems<W>(a.stages, ChartNodes<N, M, L, Real>{a.stages,
                                                                            {value_hessians},
                                                                            {filter_covariances},
                                                                            {control_jacobians},
                                                                            {cross_hessians},
                                                                            {inverse_control_hessians},
                                                                            {a.nodal}});
        }
    };
} // namespace sre
