#pragma once

namespace sre
{
    struct NodeGeometry
    {
        int stages;
        const double *nodes;
        const double *complements;
        const double *weights;
        const double *view_widths;
    };
} // namespace sre
