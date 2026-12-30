#pragma once

#include "sre/team/team_hamiltonian.cuh"

#include <type_traits>

namespace sre
{
    // LocalModes packs the Rho retained Legendre modes H_tilde_k of (46) for one inter-node view.
    template <class Real, int N, int Rho, int W>
    struct LocalModes
    {
        TeamTile<Real, Rho * 3 * N, N, W> blocks;

        SRE_HD_PART operator LocalModes<const Real, N, Rho, W>() const
            requires(!std::is_const_v<Real>)
        {
            return {blocks};
        }
        SRE_HD_PART HamiltonianView<N, Real, W> operator[](int k) const
        {
            return {blocks.template rows<3 * N>(3 * N * k)};
        }
    };
} // namespace sre
