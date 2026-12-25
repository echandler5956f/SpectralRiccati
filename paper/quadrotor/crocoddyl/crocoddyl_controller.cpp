#include "crocoddyl_controller.hpp"

#include "../flight/shooting/shooting_plan.hpp"
#include "ocp/quadratic_controls.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace crocoddyl_mpc
{
    namespace
    {
        class CrocoddylPolicy final : public flight::Policy
        {
        public:
            CrocoddylPolicy(double measured_at, flight::ShootingPlan plan, std::vector<ControlParameters> controls,
                            std::vector<Eigen::MatrixXd> gains, std::shared_ptr<const crocoddyl::StateMultibody> state)
                : Policy(measured_at), plan_(std::move(plan)), controls_(std::move(controls)), gains_(std::move(gains)),
                  state_(std::move(state))
            {
            }

            flight::Control command(double time, const flight::Measurement &latest) const override
            {
                const flight::State planned = plan_.stateAt(latest.time);
                Eigen::VectorXd deviation(state_->get_ndx());
                state_->diff(solverState(planned), solverState(latest.state), deviation);
                const auto [interval, fraction] = plan_.locate(time);
                // Crocoddyl's BoxFDDP stores Riccati gains under the sign convention du = -K dx.
                const ControlParameters corrected =
                    controls_[interval] - gains_[plan_.locate(latest.time).interval] * deviation;
                return evaluate(corrected, fraction);
            }

        private:
            flight::ShootingPlan plan_;
            std::vector<ControlParameters> controls_;
            std::vector<Eigen::MatrixXd> gains_;
            std::shared_ptr<const crocoddyl::StateMultibody> state_;
        };

        bool allFinite(const std::vector<Eigen::VectorXd> &trajectory)
        {
            return std::ranges::all_of(trajectory, [](const Eigen::VectorXd &value) { return value.allFinite(); });
        }
    } // namespace

    CrocoddylController::CrocoddylController(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights,
                                             const flight::Timing &timing, int intervals)
        : horizon_(timing.horizon), interval_(timing.horizon / static_cast<double>(intervals)),
          problem_(vehicle, weights, interval_, intervals), solver_(problem_.get_shooting())
    {
        problem_.get_shooting()->set_nthreads(1);
        solver_.set_th_stop(1e-4);
        solver_.set_th_acceptstep(0.1);
        solver_.set_reg_min(1e-9);
        solver_.set_reg_max(1e9);
        solver_.set_reg_incfactor(10.0);
        solver_.set_reg_decfactor(10.0);
    }

    std::shared_ptr<const flight::Policy> CrocoddylController::plan(const flight::Measurement &measurement,
                                                                    const flight::Reference &reference)
    {
        problem_.track(reference, measurement.time, horizon_);
        auto controls = problem_.referenceControls();
        const double elapsed = measurement.time - planned_at_;
        if (planned_ && elapsed >= 0.0 && elapsed < horizon_)
            shiftParameters(solver_.get_us(), elapsed / interval_, controls);
        controls = problem_.limited(std::move(controls));

        const auto &shooting = problem_.get_shooting();
        shooting->set_x0(solverState(measurement.state));
        constexpr double kInitialRegularization = 1e-9;
        solver_.solve(shooting->rollout_us(controls), controls, 1, true, kInitialRegularization);
        planned_ = allFinite(solver_.get_xs()) && allFinite(solver_.get_us()) && std::isfinite(solver_.get_cost());
        if (!planned_) return nullptr;
        planned_at_ = measurement.time;

        std::vector<flight::State> states;
        states.reserve(solver_.get_xs().size());
        for (const Eigen::VectorXd &state : solver_.get_xs()) states.push_back(unitState(state));
        return std::make_shared<CrocoddylPolicy>(
            measurement.time, flight::ShootingPlan(measurement.time, interval_, std::move(states)), solver_.get_us(),
            std::vector<Eigen::MatrixXd>(solver_.get_K().begin(), solver_.get_K().end()), problem_.get_state());
    }
} // namespace crocoddyl_mpc
