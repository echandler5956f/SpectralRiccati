#pragma once

#include "sre/banded/depth_bound.hpp"
#include "sre/banded/legendre_operator_table.hpp"

#include <vector>

namespace sre
{
    template <class Real>
    std::vector<Real> candidateOperators(int rho, int depth)
    {
        const CandidateDepths candidates{rho, depth};
        std::vector<Real> tables;
        for (int c = 0; c < candidates.size(); ++c)
        {
            const std::vector<Real> table = legendreOperatorTable<Real>({rho, depth}, candidates.depth(c));
            tables.insert(tables.end(), table.begin(), table.end());
        }
        return tables;
    }
} // namespace sre
