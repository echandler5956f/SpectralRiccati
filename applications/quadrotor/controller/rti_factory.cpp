#include "compiled_pairs.hpp"
#include "rti_controller.cuh"

namespace sre::quadrotor
{
    std::unique_ptr<RtiControl> makeRtiController(int rho, int depth, const Constants &constants,
                                                  const ControllerSettings &settings, const WindowReference &reference)
    {
        return makeCompiledController(
            rho, depth, [&]<int Rho, int Depth>()
            { return std::make_unique<RtiController<Rho, Depth>>(constants, settings, reference); });
    }
} // namespace sre::quadrotor
