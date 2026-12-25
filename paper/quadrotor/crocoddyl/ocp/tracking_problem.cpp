#include "tracking_problem.hpp"

#include "../../flight/shooting/weight_diagonals.hpp"

#include <crocoddyl/core/activations/weighted-quadratic.hpp>
#include <crocoddyl/core/controls/poly-two-rk.hpp>
#include <crocoddyl/core/costs/cost-sum.hpp>
#include <crocoddyl/core/costs/residual.hpp>
#include <crocoddyl/core/integrator/rk.hpp>
#include <crocoddyl/multibody/actions/free-fwddyn.hpp>
#include <pinocchio/spatial/se3.hpp>

namespace crocoddyl_mpc
{
    TrackingProblem::TrackingProblem(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights,
                                     double interval, int intervals)
        : model_(vehicle), actuation_(std::make_shared<QuadrotorActuation>(model_.state, vehicle)),
          parametrization_(
              std::make_shared<crocoddyl::ControlParametrizationModelPolyTwoRK>(kControls, crocoddyl::RKType::four)),
          lower_limits_(parametrization_->get_nu()), upper_limits_(parametrization_->get_nu()), running_(intervals)
    {
        parametrization_->convertBounds(vehicle.lower_limits, vehicle.upper_limits, lower_limits_, upper_limits_);
        std::vector<std::shared_ptr<crocoddyl::ActionModelAbstract>> stages;
        for (StageReference &reference : running_)
            stages.push_back(makeStage(vehicle, weights, interval, false, reference));
        const auto terminal = makeStage(vehicle, weights, interval, true, terminal_);
        shooting_ = std::make_shared<crocoddyl::ShootingProblem>(model_.state->zero(), stages, terminal);
    }

    // Crocoddyl accumulates CostModelSum terms in std::map key order, so keeping these string keys preserves the
    // floating-point summation order of the recorded benchmark flights.
    std::shared_ptr<crocoddyl::ActionModelAbstract> TrackingProblem::makeStage(const flight::Vehicle &vehicle,
                                                                               const flight::TrackingWeights &weights,
                                                                               double interval, bool terminal,
                                                                               StageReference &reference) const
    {
        const auto costs = std::make_shared<crocoddyl::CostModelSum>(model_.state, kControls);
        const auto add = [&](const char *name, const Eigen::VectorXd &weight, const auto &residual)
        {
            const auto activation = std::make_shared<crocoddyl::ActivationModelWeightedQuad>(weight);
            costs->addCost(name, std::make_shared<crocoddyl::CostModelResidual>(model_.state, activation, residual),
                           1.0);
        };
        const auto tracking = flight::trackingDiagonal(weights);
        reference.pose = std::make_shared<crocoddyl::ResidualModelFramePlacement>(
            model_.state, model_.body_frame, pinocchio::SE3::Identity(), kControls);
        add("standard_se3_log", tracking.head<6>(), reference.pose);
        reference.velocity = std::make_shared<TransportedVelocityResidual>(model_.state);
        add("transported_velocity", tracking.tail<6>(), reference.velocity);
        if (!terminal)
        {
            reference.control =
                std::make_shared<crocoddyl::ResidualModelControl>(model_.state, Eigen::Vector4d::Zero());
            add("body_thrust_moment_effort", flight::effortDiagonal(weights), reference.control);
        }

        const auto dynamics =
            std::make_shared<crocoddyl::DifferentialActionModelFreeFwdDynamics>(model_.state, actuation_, costs);
        dynamics->set_u_lb(vehicle.lower_limits);
        dynamics->set_u_ub(vehicle.upper_limits);
        return std::make_shared<crocoddyl::IntegratedActionModelRK>(dynamics, parametrization_, crocoddyl::RKType::four,
                                                                    interval);
    }

    void TrackingProblem::StageReference::setMotion(const flight::ReferencePoint &point) const
    {
        const Eigen::Quaterniond attitude = point.attitude.normalized();
        pose->set_reference(pinocchio::SE3(attitude.toRotationMatrix(), point.position));
        velocity->setReference(point.attitude, attitude.conjugate() * point.velocity, point.body_rate);
    }

    void TrackingProblem::track(const flight::Reference &reference, double from, double horizon)
    {
        const int intervals = static_cast<int>(running_.size());
        const double half_interval = 0.5 * (horizon / static_cast<double>(intervals));
        const auto middles = reference.window(from + half_interval, horizon, intervals);
        for (int stage = 0; stage < intervals; ++stage)
        {
            running_[stage].setMotion(middles[stage]);
            running_[stage].control->set_reference(middles[stage].control());
        }
        terminal_.setMotion(reference.window(from, horizon, intervals).back());
    }

    std::vector<ControlParameters> TrackingProblem::referenceControls() const
    {
        std::vector<ControlParameters> controls;
        const auto data = parametrization_->createData();
        for (const StageReference &stage : running_)
        {
            parametrization_->params(data, 0.0, stage.control->get_reference());
            controls.push_back(data->u);
        }
        return controls;
    }

    std::vector<ControlParameters> TrackingProblem::limited(std::vector<ControlParameters> controls) const
    {
        for (ControlParameters &control : controls) control = control.cwiseMax(lower_limits_).cwiseMin(upper_limits_);
        return controls;
    }
} // namespace crocoddyl_mpc
