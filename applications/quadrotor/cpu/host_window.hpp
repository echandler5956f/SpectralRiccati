#pragma once

#include "../controller/reference_targets.hpp"
#include "../reference/fourier_reference.cuh"

#include <algorithm>

namespace sre::quadrotor
{
    class HostWindow
    {
    public:
        virtual ~HostWindow() = default;
        virtual void sample(const ReferenceTargets &targets) const = 0;
    };

    class HostFourierWindow final : public HostWindow
    {
    public:
        void set(const FourierReference &reference) { reference_ = reference; }

        void sample(const ReferenceTargets &t) const override
        {
            const long s = t.stages;
            for (int i = 0; i < s; ++i)
            {
                double x[StateSize], u[ControlSize];
                reference_.reference(*t.constants, *t.tick_times + *t.horizons * t.nodes[i], x, u);
                for (int c = 0; c < StateSize; ++c) t.states[c * s + i] = x[c];
                for (int c = 0; c < ControlSize; ++c) t.controls[c * s + i] = u[c];
            }
            double u[ControlSize];
            reference_.reference(*t.constants, *t.tick_times + *t.horizons, t.boundary, u);
        }

    private:
        FourierReference reference_{};
    };
} // namespace sre::quadrotor
