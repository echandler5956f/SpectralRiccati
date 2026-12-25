#include "scorecard.hpp"

#include "../controller/fourier_window.hpp"

using namespace sre::quadrotor;

int main(int argc, char **argv)
{
    return runScorecard<FourierWindow>(
        argc - 1, argv + 1,
        [](const Configuration &configuration, ChainForm form, const Constants &constants,
           const ControllerSettings &settings, const FourierWindow &window)
        { return makeRtiController(configuration.rho, configuration.depth, form, constants, settings, window); });
}
