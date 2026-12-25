#pragma once

#include "../model/quadrotor_model.cuh"

#include "sre/collocation/plan_series.hpp"
#include "sre/gains/gain_table.hpp"

#include <array>
#include <utility>

namespace sre::quadrotor
{
    // FeedbackPolicy evaluates the continuous-time spectral feedback policy (38) of Section V-C. Each command averages
    // the planned polynomial wrench across the actuation interval and adds the rational HJB gain (49) at the
    // hemisphere-aligned state error.
    class FeedbackPolicy
    {
    public:
        using Plan = PlanSeries<StateSize, ControlSize>;
        using Gains = GainTable<StateSize, ControlSize>;

        FeedbackPolicy(Plan plan, Gains gains) : plan_(std::move(plan)), gains_(std::move(gains)) {}

        double get_start() const { return plan_.get_start(); }
        std::array<double, StateSize> state(double t) const { return plan_.state(t); }
        std::array<double, ControlSize> control(double from, double to) const { return plan_.controlAverage(from, to); }

        std::array<double, ControlSize> command(double from, double to, double measured_at,
                                                const std::array<double, StateSize> &x) const
        {
            std::array<double, ControlSize> u = plan_.controlAverage(from, to);
            const std::array<double, StateSize> planned = plan_.state(measured_at);
            const double sign = oppositePoses(x.data() + Qr, planned.data() + Qr) ? -1.0 : 1.0;
            const double *gain = gains_.at(measured_at);
            for (int k = 0; k < ControlSize; ++k)
                for (int e = 0; e < StateSize; ++e)
                    u[k] += gain[k * StateSize + e] * ((e < PoseSize ? sign : 1.0) * x[e] - planned[e]);
            return u;
        }

    private:
        Plan plan_;
        Gains gains_;
    };
} // namespace sre::quadrotor
