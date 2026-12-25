#include "cpu_rti_factory.hpp"

#include "compiled_pairs.hpp"
#include "cpu_rti_controller.hpp"

#include "sre/chain/chain_steps.cuh"

namespace sre::quadrotor
{
    std::unique_ptr<RtiControl> makeCpuRtiController(int rho, int depth, ChainForm form, const Constants &constants,
                                                     const ControllerSettings &settings, const HostWindow &reference,
                                                     int threads)
    {
        return makeCompiledController(
            rho, depth, form, [&]<int Rho, int Depth, class Step>()
            { return std::make_unique<CpuRtiController<Rho, Depth, Step>>(constants, settings, reference, threads); });
    }
} // namespace sre::quadrotor
