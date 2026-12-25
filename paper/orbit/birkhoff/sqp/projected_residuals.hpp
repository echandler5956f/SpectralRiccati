#pragma once

#include "../linalg/scaled_spaces.hpp"

#include <vector>

namespace birkhoff
{
    struct ProjectedResiduals
    {
        std::vector<double> projection_norms;
        std::vector<Vector> residuals, projections;

        // Following ROL [19], this safeguard monitors ||T^-1 - I||_1 on the normalized residual Gram matrix to detect
        // loss of orthogonality under inexact projections.
        bool lostOrthogonality(const ScaledSpaces &spaces) const;
    };
} // namespace birkhoff
