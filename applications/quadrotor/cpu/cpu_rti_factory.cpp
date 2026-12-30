#include "cpu_rti_factory.hpp"

#include "compiled_pairs.hpp"
#include "cpu_rti_controller.hpp"

namespace sre::quadrotor
{
    std::unique_ptr<RtiControl> makeCpuRtiController(int rho, int depth, const Constants &constants,
                                                     const ControllerSettings &settings, const HostWindow &reference,
                                                     int threads)
    {
        return makeCompiledController(
            rho, depth, [&]<int Rho, int Depth>()
            { return std::make_unique<CpuRtiController<Rho, Depth>>(constants, settings, reference, threads); });
    }
} // namespace sre::quadrotor
