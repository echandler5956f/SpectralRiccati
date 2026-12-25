#pragma once

#include <vector>

namespace sre::legendre
{
    std::vector<long double> chebyshevPoints(int order);
    std::vector<long double> leafInterpolation(int order, int leaf, int max_leaf);
    std::vector<long double> childInterpolation(int order);
    std::vector<long double> lambdaAtIntegers(int count);
    std::vector<long double> levelDifferenceFactors(int order, int leaf, int levels);
} // namespace sre::legendre
