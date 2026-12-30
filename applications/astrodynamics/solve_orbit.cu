#include "orbit_instances.hpp"

#include <cstdio>
#include <cstdlib>

using sre::astrodynamics::Instance;

std::vector<Instance> &sre::astrodynamics::instances()
{
    static std::vector<Instance> all;
    return all;
}

// Each build of solve_orbit_instance.cu registers one compiled (rho, s_j, bits) solver in instances(), and main picks
// the one matching the command-line flags for the Section VIII-A orbital transfer.
int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: solve_orbit <exponent | stages >= 100> [s_j = 16] [krylov tolerance = 1e-7] "
                             "[krylov cap = 3000] [rho = 2] [lattice bits = 64]\n");
        return 1;
    }
    const int depth = argc > 2 ? std::atoi(argv[2]) : 16;
    const int rho = argc > 5 ? std::atoi(argv[5]) : 2;
    const int bits = argc > 6 ? std::atoi(argv[6]) : 64;
    for (const Instance &instance : sre::astrodynamics::instances())
        if (instance.rho == rho && instance.depth == depth && instance.bits == bits) return instance.solve(argc, argv);
    std::fprintf(stderr,
                 "(rho, s_j, bits) = (%d, %d, %d) is not compiled: add %d_%d_%d to SRE_ORBIT_INSTANCES. Compiled:", rho,
                 depth, bits, rho, depth, bits);
    for (const Instance &instance : sre::astrodynamics::instances())
        std::fprintf(stderr, " (%d, %d, %d)", instance.rho, instance.depth, instance.bits);
    std::fprintf(stderr, "\n");
    return 1;
}
