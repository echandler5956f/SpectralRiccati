#pragma once

#include "../../flight/problem.hpp"
#include "../../flight/shooting/shooting_reference.hpp"
#include "../../flight/vehicle/vehicle.hpp"
#include "../callbacks/implicit_dynamics.hpp"
#include "../callbacks/stage_cost.hpp"
#include "handles.hpp"

#include <Eigen/Core>

#include <array>
#include <memory>
#include <vector>

namespace acados_mpc
{
    using flight::Control;
    using flight::State;
    using Gain = Eigen::Matrix<double, 4, 13>;

    class TrackingOcp
    {
    public:
        TrackingOcp(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights, double horizon,
                    int intervals);
        TrackingOcp(const TrackingOcp &) = delete;
        TrackingOcp &operator=(const TrackingOcp &) = delete;

        int get_intervals() const { return intervals_; }
        double get_interval() const { return interval_; }

        void setInitialState(const State &state);
        void setReference(const flight::ShootingReference &reference);

        State state(int stage) const;
        Control control(int stage) const;
        void setState(int stage, State state);
        void setControl(int stage, Control control);

        bool step();
        std::vector<Gain> gains();

    private:
        static constexpr int kStates = 13, kControls = 4;

        void setDimensions();
        void setModels();
        void setConstraints(const flight::Vehicle &vehicle);
        void setCost(int stage, const char *field, void *value);
        void setDynamics(int stage, const char *field, void *value);
        void setConstraint(int stage, const char *field, void *value);

        int intervals_;
        double interval_;
        ImplicitDynamics dynamics_;
        std::vector<std::unique_ptr<StageCost<kRunningRows>>> running_costs_;
        StageCost<kTrackingRows> terminal_cost_;
        std::array<double, kRunningRows * kRunningRows> running_weight_;
        std::array<double, kTrackingRows * kTrackingRows> terminal_weight_;
        Handles acados_;
    };
} // namespace acados_mpc
