#include "compiled_pairs.hpp"
#include "rti_controller.cuh"

namespace sre::quadrotor
{
    std::unique_ptr<RtiControl> makeRtiController(int rho, int depth, ChainForm form, const Constants &constants,
                                                  const ControllerSettings &settings, const WindowReference &reference)
    {
        return makeCompiledController(
            rho, depth, form, [&]<int Rho, int Depth, class Step>()
            { return std::make_unique<RtiController<Rho, Depth, Step>>(constants, settings, reference); });
    }
} // namespace sre::quadrotor
