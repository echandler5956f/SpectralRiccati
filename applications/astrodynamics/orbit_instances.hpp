#pragma once

#include <vector>

namespace sre::astrodynamics
{
    struct Instance
    {
        int rho, depth, bits;
        int (*solve)(int argc, char **argv);
    };

    std::vector<Instance> &instances();
} // namespace sre::astrodynamics
