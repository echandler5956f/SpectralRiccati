#pragma once

#include "sre/collocation/collocation_kernels.cuh"
#include "sre/legendre/legendre_constants.hpp"
#include "sre/linalg/packed.hpp"

namespace sre::cpu
{
    // GPU launches assign one thread per (component, stage) entry so adjacent warp lanes coalesce across s. On the CPU,
    // these specializations fix one state or costate component and stream contiguously across all s stages or modes.
    template <class F>
    void runAcrossNodes(const F &, int) = delete;

    template <int N, class K>
    void runAcrossNodes(const IntegrateModes<N, K> &f, int d)
    {
        const long s = f.stages;
        const K tau = K(f.horizons[0]);
        const K *__restrict__ rates = f.rates + d * s;
        K *__restrict__ modes = f.modes + d * s;
#pragma GCC ivdep
        for (long k = 1; k < s - 1; ++k)
            modes[k] =
                tau * (integrationWeight<K>(int(k)) * rates[k - 1] - integrationWeight<K>(int(k) + 1) * rates[k + 1]);
        f(0, int(d * s));
        if (s > 1) f(0, int(d * s + s - 1));
    }

    template <int N, class K>
    void runAcrossNodes(const NodalProduct<N, K> &f, int r)
    {
        constexpr int Triangle = TriangleSize<N>;
        const long s = f.stages;
        const K *drift = f.nodal_hamiltonians, *authority = drift + N * N * s, *curvature = authority + Triangle * s;
        const bool state = r < N;
        const K sign = state ? K(1) : K(-1);
        K *__restrict__ sum = f.out + r * s;
        for (long i = 0; i < s; ++i) sum[i] = f.forcing ? K(f.forcing[r * s + i]) : K(0);
        for (int c = 0; c < N; ++c)
        {
            const K *__restrict__ h_state = state ? drift + (r * N + c) * s : curvature + packedIndex<N>(r - N, c) * s;
            const K *__restrict__ h_costate =
                state ? authority + packedIndex<N>(r, c) * s : drift + (c * N + r - N) * s;
            if (f.states)
            {
                const K *__restrict__ x = f.states + c * s, *__restrict__ costate = f.states + (N + c) * s;
#pragma GCC ivdep
                for (long i = 0; i < s; ++i) sum[i] += sign * h_state[i] * x[i] - h_costate[i] * costate[i];
            }
            else
            {
                const K x = sign * K(f.anchors[c]), costate = K(f.anchors[N + c]);
#pragma GCC ivdep
                for (long i = 0; i < s; ++i) sum[i] += h_state[i] * x - h_costate[i] * costate;
            }
        }
    }

    template <class F>
    concept HasNodeLoop = requires(const F &f) { runAcrossNodes(f, 0); };
} // namespace sre::cpu
