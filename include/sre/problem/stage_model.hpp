#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/linalg/matrix.hpp"
#include "sre/team/team.cuh"

#include <concepts>

namespace sre
{
    template <int N, int M>
    struct StageArrays
    {
        double *dynamics, *state_jacobian, *control_jacobian, *state_hessian, *control_hessian, *cross_hessian,
            *state_gradient, *control_gradient;
    };

    template <int N>
    struct TerminalArrays
    {
        double *gradient, *hessian;
    };

    template <int N, int M, int W>
    struct StageWork
    {
        TeamArray<double, N, W> dynamics, state_gradient;
        TeamArray<double, N * N, W> state_jacobian, state_hessian;
        TeamArray<double, N * M, W> control_jacobian, cross_hessian;
        TeamArray<double, M * M, W> control_hessian;
        TeamArray<double, M, W> control_gradient;

        SRE_HD explicit StageWork(TeamArena<W> &arena)
            : dynamics(arena), state_gradient(arena), state_jacobian(arena), state_hessian(arena),
              control_jacobian(arena), cross_hessian(arena), control_hessian(arena), control_gradient(arena)
        {
        }
        SRE_HD StageArrays<N, M> arrays()
        {
            return {dynamics.data(),        state_jacobian.data(), control_jacobian.data(), state_hessian.data(),
                    control_hessian.data(), cross_hessian.data(),  state_gradient.data(),   control_gradient.data()};
        }
    };

    template <int N, int W>
    struct TerminalWork
    {
        TeamArray<double, N, W> gradient;
        TeamArray<double, N * N, W> hessian;

        SRE_HD explicit TerminalWork(TeamArena<W> &arena) : gradient(arena), hessian(arena) {}
        SRE_HD TerminalArrays<N> arrays() { return {gradient.data(), hessian.data()}; }
    };

    template <int N, class Real>
    struct StageValue
    {
        Vector<Real, N> dynamics;
        Real cost;
    };

    template <class P, class Real>
    concept HasStageValues = requires(const typename P::Data &data, int b, int i, const Vector<Real, P::State> &x,
                                      const Vector<Real, P::Control> &u) {
        { P::template evaluate<Real>(data, b, i, x, u) } -> std::same_as<StageValue<P::State, Real>>;
        { P::template terminalCost<Real>(data, b, x) } -> std::same_as<Real>;
    };

    // An optimal control problem supplies the pointwise derivatives of the Bolza problem (1) that form the LQ
    // subproblem (2). At each Gauss-Legendre node, linearize fills the row-major stage blocks of (6). At the horizon
    // end, terminal fills the terminal gradient and row-major Hessian.
    // Scalar callbacks evaluate and terminalCost run on a single thread in double at iterates and DoubleFloat during
    // line search.
    //
    // The counter step counts accepted SQP steps for problem b so continuation schedules can anneal a surrogate model
    // toward the target problem. Both evaluate and terminalCost omit step so merit and stopping tests always
    // measure the unmodified problem.
    template <class P>
    concept IsOptimalControlProblem =
        HasStageValues<P, double> && HasStageValues<P, DoubleFloat> &&
        requires(const Team<kWarpLanes> &team, const typename P::Data &data, int b, int i, int step, const double *x,
                 const double *u, const double *costate, const StageArrays<P::State, P::Control> &stage,
                 const TerminalArrays<P::State> &terminal, typename P::template Work<kWarpLanes> &work) {
            P::linearize(team, data, b, i, step, x, u, costate, stage, work);
            P::terminal(team, data, b, step, x, terminal, work);
        };
} // namespace sre
