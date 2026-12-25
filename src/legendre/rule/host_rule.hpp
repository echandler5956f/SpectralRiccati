#pragma once

#include <vector>

namespace sre::legendre
{
    // HostRule parameterizes each ascending Gauss-Legendre node as c_j = sin^2(theta_j / 2) through its small angular
    // offset from the uniform base angle (4j + 3) pi / (4s + 2). Storing that perturbation directly prevents endpoint
    // cancellation when complements 1 - c_j and view widths c_j - c_{j-1} are formed.
    struct HostRule
    {
        std::vector<long double> angle_offsets;
        std::vector<long double> weights;
    };

    HostRule computeHostRule(int stages);
    long double nodeAngle(const HostRule &rule, int j);

    struct HostNodes
    {
        std::vector<double> nodes, complements, weights, view_widths;
    };

    HostNodes nodesOf(const HostRule &rule);
} // namespace sre::legendre
