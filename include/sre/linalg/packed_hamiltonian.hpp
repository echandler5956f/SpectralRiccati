#pragma once

#include "sre/linalg/packed.hpp"

namespace sre
{
    // A packed Pontryagin Hamiltonian in (17) stores the N^2 entries of A followed by the upper triangles of N and Q.
    template <int N>
    inline constexpr int PackedHamiltonianSize = N * N + 2 * TriangleSize<N>;
} // namespace sre
