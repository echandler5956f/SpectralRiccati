#pragma once

#include "sre/problem/stage_model.hpp"
#include "sre/team/team.cuh"

#include <cmath>

namespace sre::test
{
    template <class P>
    struct ConcaveControls : P
    {
        struct Data : P::Data
        {
            int concave;
        };

        template <int W>
        SRE_DEVICE static void linearize(const Team<W> &team, const Data &d, int b, int i, int step, const double *x,
                                         const double *u, const double *costate,
                                         const StageArrays<P::State, P::Control> &m, typename P::template Work<W> &w)
        {
            P::linearize(team, d, b, i, step, x, u, costate, m, w);
            if (b != d.concave) return;
            team.sync();
            team.template forEach<P::Control * P::Control>([&](int e)
                                                           { m.control_hessian[e] = -fabs(m.control_hessian[e]); });
        }
    };
} // namespace sre::test
