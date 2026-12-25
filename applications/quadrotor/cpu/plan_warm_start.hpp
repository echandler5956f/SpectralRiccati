#pragma once

#include "../controller/reference_targets.hpp"
#include "../model/quadrotor_model.cuh"

#include "sre/collocation/legendre_recurrence.hpp"
#include "sre/collocation/node_geometry.hpp"
#include "sre/cpu/rows/table_product.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace sre::quadrotor
{
    // Enforce hemisphere continuity on the double-covered SE(3) pose trajectory from node 0 through the terminal
    // boundary and align x0 to node 0's sign branch.
    inline std::array<double, 4> alignPoses(const ReferenceTargets &t, double *initial_states)
    {
        const long s = t.stages;
        std::array<double, 4> first{}, previous{};
        for (int i = 0; i <= s; ++i)
        {
            double *pose = i < s ? t.states + i : t.boundary;
            const long stride = i < s ? s : 1;
            std::array<double, 4> qr;
            for (int k = 0; k < 4; ++k) qr[k] = pose[(Qr + k) * stride];
            if (i > 0 && oppositePoses(qr.data(), previous.data()))
            {
                for (int c = 0; c < PoseSize; ++c) pose[c * stride] = -pose[c * stride];
                for (double &q : qr) q = -q;
            }
            if (i == 0) first = qr;
            previous = qr;
        }
        if (oppositePoses(initial_states + Qr, first.data()))
            for (int c = 0; c < PoseSize; ++c) initial_states[c] = -initial_states[c];
        return first;
    }

    // PlanWarmStart evaluates the Legendre series of the prior tick's primal plan across overlapping shifted nodes and
    // seeds nodes advancing past the prior horizon from the reference trajectory.
    class PlanWarmStart
    {
    public:
        static constexpr int Fields = StateSize + ControlSize;

        explicit PlanWarmStart(int stages)
            : stages_(stages), recurrence_(legendreRecurrence(stages)), basis_(std::size_t(stages) * stages),
              modes_(std::size_t(Fields) * stages), interleaved_(std::size_t(Together) * stages),
              values_(std::size_t(Together) * stages)
        {
        }

        void clear() { planned_ = false; }
        double *rateModes() { return modes_.data(); }
        double *controlModes() { return modes_.data() + long(StateSize) * stages_; }
        void setPlan(double time, const double *initial_states)
        {
            planned_ = true;
            time_ = time;
            std::copy_n(initial_states + Qr, 4, pose_.begin());
        }

        void sample(const ReferenceTargets &t, const std::array<double, 4> &first_pose, double *rates, double *controls)
        {
            const long s = stages_;
            const double shift = planned_ ? (*t.tick_times - time_) / *t.horizons : 1.0;
            const int kept = planned_ ? int(std::upper_bound(t.nodes, t.nodes + s, 1.0 - shift) - t.nodes) : 0;
            auto field = [&](int f) { return f < StateSize ? rates + f * s : controls + (f - StateSize) * s; };
            if (kept > 0)
            {
                for (int i = 0; i < kept; ++i)
                    tabulatedLegendreSeries(stages_, t.nodes[i] + shift, recurrence_.data(),
                                            [&](int k, double p) { basis_[k * s + i] = p; });
                const double pose_sign = oppositePoses(pose_.data(), first_pose.data()) ? -1.0 : 1.0;
                for (int f = 0; f < Fields; f += Together)
                {
                    for (int l = 0; l < Together; ++l)
                        for (long k = 0; k < s; ++k)
                            interleaved_[k * Together + l] = modes_[std::min(f + l, Fields - 1) * s + k];
                    cpu::TableProduct::apply(interleaved_.data(), stages_, basis_.data(), s, kept, values_.data(), s);
                    for (int l = 0; l < Together && f + l < Fields; ++l)
                        for (int i = 0; i < kept; ++i)
                            field(f + l)[i] = (f + l < PoseSize ? pose_sign : 1.0) * values_[l * s + i];
                }
            }
            for (int i = kept; i < s; ++i)
            {
                double x[StateSize], u[ControlSize], v[StateSize];
                for (int c = 0; c < StateSize; ++c) x[c] = t.states[c * s + i];
                for (int c = 0; c < ControlSize; ++c) controls[c * s + i] = u[c] = t.controls[c * s + i];
                dynamics(*t.constants, x, u, v);
                for (int c = 0; c < StateSize; ++c) rates[c * s + i] = v[c];
            }
        }

    private:
        static constexpr int Together = cpu::TableProduct::Fields;

        int stages_;
        std::vector<double> recurrence_, basis_, modes_, interleaved_, values_;
        bool planned_ = false;
        double time_ = 0;
        std::array<double, 4> pose_{};
    };
} // namespace sre::quadrotor
