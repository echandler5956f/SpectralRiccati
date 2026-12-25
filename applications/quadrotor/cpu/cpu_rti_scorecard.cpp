#include "cpu_rti_factory.hpp"
#include "host_window.hpp"

#include "../scorecard/scorecard.hpp"

#include <cstdio>
#include <cstdlib>

using namespace sre::quadrotor;

int main(int argc, char **argv)
{
    const int threads = argc > 1 ? std::atoi(argv[1]) : 0;
    if (threads < 1)
    {
        std::fprintf(stderr, "usage: %s threads [s,rho,s_j ...]\n", argv[0]);
        return 1;
    }
    return runScorecard<HostFourierWindow>(argc - 2, argv + 2,
                                           [threads](const Configuration &configuration, ChainForm form,
                                                     const Constants &constants, const ControllerSettings &settings,
                                                     const HostFourierWindow &window)
                                           {
                                               return makeCpuRtiController(configuration.rho, configuration.depth, form,
                                                                           constants, settings, window, threads);
                                           });
}
