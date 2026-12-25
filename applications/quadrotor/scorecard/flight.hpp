#pragma once

#include "plant.hpp"

#include "../controller/rti_control.hpp"
#include "../reference/fourier_reference.cuh"

#include <chrono>
#include <cmath>
#include <vector>

namespace sre::quadrotor
{
    // Flights run for 2.0 s and score 3D position RMSE over the final 0.5 s after initial transients decay.
    // Replanning at 200 Hz while updating policy (38) at 10 kHz cuts zero-order-hold error by two orders of magnitude
    // relative to a 1 kHz hold.
    inline constexpr double kFlightDuration = 2.0;
    inline constexpr double kWindowStart = 1.5;
    inline constexpr double kTick = 0.005;
    inline constexpr long kCommandsPerTick = 50;
    inline constexpr double kCommandPeriod = kTick / kCommandsPerTick;

    inline ControllerSettings flightSettings(int stages)
    {
        ControllerSettings settings;
        settings.stages = stages;
        settings.gain_samples = kCommandsPerTick;
        settings.gain_spacing = kCommandPeriod;
        return settings;
    }

    struct FlightRecord
    {
        std::vector<double> latencies;
        long krylov_steps = 0;
        double squared_error = 0;
        long samples = 0;
    };

    template <class Window>
    FlightRecord fly(RtiControl &controller, Window &window, const Constants &c, const FourierReference &reference,
                     double start, std::array<double, StateSize> x)
    {
        window.set(reference);
        controller.start();
        const long ticks = std::lround(kFlightDuration / kTick);
        const long command_steps = std::lround(kCommandPeriod / kPlantStep);
        const long window_step = std::lround(kWindowStart / kPlantStep);
        FlightRecord record;
        long step = 0;
        for (long tick = 0; tick < ticks; ++tick)
        {
            const double t0 = start + tick * kTick;
            const auto launched = std::chrono::steady_clock::now();
            const RtiTick planned = controller.tick(t0, x);
            record.latencies.push_back(
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - launched).count());
            record.krylov_steps += planned.krylov_steps;
            const FeedbackPolicy &policy = planned.policy;
            for (long q = 0; q < kCommandsPerTick; ++q)
            {
                const double from = t0 + q * kCommandPeriod;
                const std::array<double, ControlSize> u =
                    saturate(c, policy.command(from, from + kCommandPeriod, from, x));
                for (long k = 0; k < command_steps; ++k)
                {
                    x = plantStep(c, x, u);
                    if (++step <= window_step) continue;
                    double p[3], p_reference[3];
                    decodePosition(x.data() + Qd, x.data() + Qr, p);
                    reference.position(start + step * kPlantStep, p_reference);
                    for (int a = 0; a < 3; ++a)
                        record.squared_error += (p[a] - p_reference[a]) * (p[a] - p_reference[a]);
                    ++record.samples;
                }
            }
        }
        return record;
    }
} // namespace sre::quadrotor
