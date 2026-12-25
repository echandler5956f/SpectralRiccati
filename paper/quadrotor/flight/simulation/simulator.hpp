#pragma once

#include "../control/controller.hpp"
#include "../problem.hpp"
#include "../vehicle/rigid_body.hpp"

namespace flight
{
    class Simulator
    {
    public:
        Simulator(const Vehicle &vehicle, double integration_step, const Eigen::Vector3d &position);

        const State &get_state() const { return state_; }
        void advance(const Control &control, double duration);

        Measurement flyPeriod(const Control &control, double time, const Timing &timing);

    private:
        void step(const Control &control, double dt);

        RigidBody body_;
        double integration_step_;
        State state_ = State::Zero();
    };
} // namespace flight
