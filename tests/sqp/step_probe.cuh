#pragma once

#include "sre/problem/stage_model.hpp"
#include "sre/runtime/shared_count.hpp"
#include "sre/team/team.cuh"

namespace sre::test
{
    template <class P>
    struct StepProbe : P
    {
        struct Data : P::Data
        {
            int stages, rows;
            int *node_visits;
            int *terminal_calls;
        };

        template <int W>
        SRE_DEVICE static void linearize(const Team<W> &team, const Data &d, int b, int i, int step, const double *x,
                                         const double *u, const double *costate,
                                         const StageArrays<P::State, P::Control> &m, typename P::template Work<W> &w)
        {
            if (team.lane == 0) addShared(d.node_visits + (long(b) * d.rows + step) * d.stages + i, 1);
            P::linearize(team, d, b, i, step, x, u, costate, m, w);
        }

        template <int W>
        SRE_DEVICE static void terminal(const Team<W> &team, const Data &d, int b, int step, const double *x_f,
                                        const TerminalArrays<P::State> &m, typename P::template Work<W> &w)
        {
            if (team.lane == 0) addShared(d.terminal_calls + long(b) * d.rows + step, 1);
            P::terminal(team, d, b, step, x_f, m, w);
        }

        template <class Real>
        SRE_DEVICE static Real terminalCost(const Data &d, int b, const Vector<Real, P::State> &x)
        {
            return P::template terminalCost<Real>(d, b, x);
        }
    };
} // namespace sre::test
