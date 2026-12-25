#include "simulator.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Geometry>

namespace flight
{
    namespace
    {
        State withUnitAttitude(State state)
        {
            const Eigen::Quaterniond attitude(state(6), state(3), state(4), state(5));
            state.segment<4>(kAttitude) = attitude.normalized().coeffs();
            return state;
        }
    } // namespace

    Simulator::Simulator(const Vehicle &vehicle, double integration_step, const Eigen::Vector3d &position)
        : body_(vehicle), integration_step_(integration_step)
    {
        state_.segment<3>(kPosition) = position;
        state_(kAttitude + 3) = 1.0;
    }

    void Simulator::advance(const Control &control, double duration)
    {
        const long steps = std::max(1L, std::lround(duration / integration_step_));
        for (long i = 0; i < steps; ++i) step(control, duration / static_cast<double>(steps));
    }

    Measurement Simulator::flyPeriod(const Control &control, double time, const Timing &timing)
    {
        const double period = timing.command_period;
        const double measured_after = timing.measurement_offset > 0.0 ? timing.measurement_offset : period;
        advance(control, measured_after);
        const Measurement measurement{time + measured_after, state_};
        if (measured_after < period) advance(control, period - measured_after);
        return measurement;
    }

    void Simulator::step(const Control &control, double dt)
    {
        const auto derivative = [&](const State &state) { return body_.derivative(withUnitAttitude(state), control); };
        const State initial = withUnitAttitude(state_);
        const State k1 = derivative(initial);
        const State k2 = derivative(initial + 0.5 * dt * k1);
        const State k3 = derivative(initial + 0.5 * dt * k2);
        const State k4 = derivative(initial + dt * k3);
        State next = withUnitAttitude(initial + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4));
        if (next.segment<4>(kAttitude).dot(initial.segment<4>(kAttitude)) < 0.0) next.segment<4>(kAttitude) *= -1.0;
        state_ = next;
    }
} // namespace flight
