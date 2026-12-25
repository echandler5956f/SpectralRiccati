#pragma once

#include "sre/legendre/legendre_constants.hpp"
#include "sre/linalg/matrix.hpp"
#include "sre/linalg/packed.hpp"
#include "sre/linalg/packed_hamiltonian.hpp"
#include "sre/runtime/host_device.hpp"

namespace sre
{
    // IntegrateModes applies the Legendre integration operator X in (8) and (40) to modal state-costate rates.
    // Mode zero closes the mean costate with the terminal boundary coupling from (23)-(24).
    template <int N, class K>
    struct IntegrateModes
    {
        static constexpr int Pair = 2 * N;
        int stages;
        const double *horizons, *terminal_hessians, *anchors;
        const K *rates;
        K *modes;

        SRE_DEVICE void operator()(int b, int e) const
        {
            const int s = stages, d = e / s, k = e % s;
            const K tau = K(horizons[b]);
            const K *v = rates + long(b) * Pair * s;
            const K *field = v + long(d) * s;
            K value = (k == 0 ? K(0.5) : integrationWeight<K>(k)) * field[k == 0 ? 0 : k - 1];
            if (k + 1 < s) value -= integrationWeight<K>(k + 1) * field[k + 1];
            if (k == 0 && d >= N)
            {
                const double *q_f = terminal_hessians + long(b) * TriangleSize<N>;
                value -= v[long(d) * s];
#pragma unroll
                for (int c = 0; c < N; ++c) value += K(q_f[packedIndex<N>(d - N, c)]) * v[long(c) * s];
            }
            value *= tau;
            if (k == 0 && anchors) value += K(anchors[long(b) * Pair + d]);
            modes[(long(b) * Pair + d) * s + k] = value;
        }
    };

    template <int N, class K>
    struct NodalProduct
    {
        static constexpr int Pair = 2 * N, T = TriangleSize<N>;
        int stages;
        const K *nodal_hamiltonians, *states;
        const double *anchors, *forcing;
        K *out;

        SRE_DEVICE void operator()(int b, int e) const
        {
            const int s = stages, i = e % s, r = e / s;
            const long node = long(b) * Pair * s + i;
            const K *h = nodal_hamiltonians + long(b) * PackedHamiltonianSize<N> * s + i;
            auto z = [&](int c) { return states ? states[node + c * s] : K(anchors[long(b) * Pair + c]); };
            K sum = forcing ? K(forcing[node + r * s]) : K(0);
            if (r < N)
            {
#pragma unroll
                for (int c = 0; c < N; ++c)
                    sum += h[(r * N + c) * s] * z(c) - h[(N * N + packedIndex<N>(r, c)) * s] * z(N + c);
            }
            else
            {
#pragma unroll
                for (int c = 0; c < N; ++c)
                    sum -= h[(N * N + T + packedIndex<N>(r - N, c)) * s] * z(c) + h[(c * N + r - N) * s] * z(N + c);
            }
            out[node + r * s] = sum;
        }
    };
} // namespace sre
