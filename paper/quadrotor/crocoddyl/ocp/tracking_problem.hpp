#pragma once

#include "../../flight/problem.hpp"
#include "../../flight/reference/reference.hpp"
#include "../model/quadrotor_actuation.hpp"
#include "../model/quadrotor_model.hpp"
#include "../model/transported_velocity_residual.hpp"
#include "quadratic_controls.hpp"

#include <crocoddyl/core/control-base.hpp>
#include <crocoddyl/core/optctrl/shooting.hpp>
#include <crocoddyl/core/residuals/control.hpp>
#include <crocoddyl/multibody/residuals/frame-placement.hpp>

#include <memory>
#include <vector>

namespace crocoddyl_mpc
{
    class TrackingProblem
    {
    public:
        TrackingProblem(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights, double interval,
                        int intervals);

        // Crocoddyl holds a single cost reference across all four RK4 substeps of an interval. Sampling running
        // stages at interval midpoints centers that approximation while the terminal stage samples the horizon end.
        void track(const flight::Reference &reference, double from, double horizon);

        const std::shared_ptr<crocoddyl::ShootingProblem> &get_shooting() const { return shooting_; }
        const std::shared_ptr<crocoddyl::StateMultibody> &get_state() const { return model_.state; }
        std::vector<ControlParameters> referenceControls() const;
        std::vector<ControlParameters> limited(std::vector<ControlParameters> controls) const;

    private:
        struct StageReference
        {
            std::shared_ptr<crocoddyl::ResidualModelFramePlacement> pose;
            std::shared_ptr<TransportedVelocityResidual> velocity;
            std::shared_ptr<crocoddyl::ResidualModelControl> control;

            void setMotion(const flight::ReferencePoint &point) const;
        };

        std::shared_ptr<crocoddyl::ActionModelAbstract> makeStage(const flight::Vehicle &vehicle,
                                                                  const flight::TrackingWeights &weights,
                                                                  double interval, bool terminal,
                                                                  StageReference &reference) const;

        QuadrotorModel model_;
        std::shared_ptr<QuadrotorActuation> actuation_;
        std::shared_ptr<crocoddyl::ControlParametrizationModelAbstract> parametrization_;
        ControlParameters lower_limits_;
        ControlParameters upper_limits_;
        std::vector<StageReference> running_;
        StageReference terminal_;
        std::shared_ptr<crocoddyl::ShootingProblem> shooting_;
    };
} // namespace crocoddyl_mpc
