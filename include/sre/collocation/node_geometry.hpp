#pragma once

namespace sre
{
    // NodeGeometry holds the s Gauss-Legendre nodes c_i on (0, 1), their complements 1 - c_i, weights b_i, and the
    // s + 1 inter-node widths c_j - c_{j-1}. We store 1 - c_i and c_j - c_{j-1} directly rather than subtracting
    // nodes in double precision, which would lose digits near 0 and 1.
    struct NodeGeometry
    {
        int stages;
        const double *nodes;
        const double *complements;
        const double *weights;
        const double *view_widths;
    };
} // namespace sre
