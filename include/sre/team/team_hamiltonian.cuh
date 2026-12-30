#pragma once

#include "sre/linalg/packed_hamiltonian.hpp"
#include "sre/team/tile.cuh"

#include <type_traits>

namespace sre
{
    // HamiltonianView stores a 2N x 2N Hamiltonian of (17)-(18) through its three N x N blocks A, N, and Q, with N
    // and Q symmetric.
    template <int N, class Real, int W>
    struct HamiltonianView
    {
        TeamTile<Real, 3 * N, N, W> blocks;

        SRE_HD_PART operator HamiltonianView<N, const Real, W>() const
            requires(!std::is_const_v<Real>)
        {
            return {blocks};
        }
        SRE_HD_PART TeamTile<Real, N, N, W> drift() const { return blocks.template rows<N>(0); }
        SRE_HD_PART TeamTile<Real, N, N, W> authority() const { return blocks.template rows<N>(N); }
        SRE_HD_PART TeamTile<Real, N, N, W> curvature() const { return blocks.template rows<N>(2 * N); }
    };

    template <int N, class Real, int W>
    SRE_HD void expandHamiltonianEntry(Real x, int e, HamiltonianView<N, Real, W> h)
    {
        constexpr int T = TriangleSize<N>;
        if (e < N * N)
        {
            h.drift()[e] = x;
            return;
        }
        int r, c;
        packedEntry<N>((e - N * N) % T, r, c);
        const auto block = e < N * N + T ? h.authority() : h.curvature();
        block(r, c) = block(c, r) = x;
    }
} // namespace sre
