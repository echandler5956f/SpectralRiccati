#pragma once

#include "host_window.hpp"

#include "../controller/rti_control.hpp"

#include <memory>

namespace sre::quadrotor
{
    std::unique_ptr<RtiControl> makeCpuRtiController(int rho, int depth, ChainForm form, const Constants &constants,
                                                     const ControllerSettings &settings, const HostWindow &reference,
                                                     int threads);
} // namespace sre::quadrotor
