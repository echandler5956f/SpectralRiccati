#pragma once

#include "sre/banded/chain_coefficient_table.hpp"
#include "sre/banded/depth_bound.hpp"

#include <vector>

namespace sre
{
    template <class Real>
    std::vector<Real> candidateCoefficients(int rho, int depth)
    {
        const CandidateDepths candidates{rho, depth};
        std::vector<Real> tables;
        for (int c = 0; c < candidates.size(); ++c)
        {
            const std::vector<Real> table = chainCoefficientTable<Real>({rho, depth}, candidates.depth(c));
            tables.insert(tables.end(), table.begin(), table.end());
        }
        return tables;
    }
} // namespace sre
