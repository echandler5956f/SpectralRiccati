#include "acados_controller.hpp"

#include "../flight/shooting/shifted_controls.hpp"
#include "../flight/shooting/shooting_plan.hpp"
#include "model/quadrotor_ode.hpp"

#include <utility>

namespace acados_mpc
{
    namespace
    {
        class AcadosPolicy final : public flight::Policy
        {
        public:
            AcadosPolicy(double measured_at, double interval, std::vector<State> states, std::vector<Control> controls,
                         std::vector<Gain> gains)
                : Policy(measured_at), plan_(measured_at, interval, std::move(states)), controls_(std::move(controls)),
                  gains_(std::move(gains))
            {
            }

            Control command(double time, const flight::Measurement &latest) const override
            {
                Control control = controls_[plan_.locate(time).interval];
                const State planned = plan_.stateAt(latest.time);
                const Control correction = gains_[plan_.locate(latest.time).interval] * (latest.state - planned);
                control += correction;
                return control;
            }

        private:
            flight::ShootingPlan plan_;
            std::vector<Control> controls_;
            std::vector<Gain> gains_;
        };

        void normalizeAttitude(State &state) { state.segment<4>(flight::kAttitude).normalize(); }
    } // namespace

    AcadosController::AcadosController(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights,
                                       const flight::Timing &timing, int intervals)
        : vehicle_(vehicle), horizon_(timing.horizon), ocp_(vehicle, weights, timing.horizon, intervals)
    {
    }

    std::shared_ptr<const flight::Policy> AcadosController::plan(const flight::Measurement &measurement,
                                                                 const flight::Reference &reference)
    {
        const int intervals = ocp_.get_intervals();
        const auto tracked = flight::shootingReference(reference, measurement.time, horizon_, intervals);
        State measured = measurement.state;
        normalizeAttitude(measured);
        ocp_.setReference(tracked);
        ocp_.setInitialState(measured);
        const double elapsed = measurement.time - planned_at_;
        if (planned_ && elapsed >= 0.0 && elapsed < intervals * ocp_.get_interval())
            seedFromPrevious(measured, tracked, elapsed);
        else seedFromReference(measured, tracked);

        planned_ = ocp_.step();
        if (!planned_) return nullptr;
        planned_at_ = measurement.time;
        std::vector<State> states(intervals + 1);
        std::vector<Control> controls(intervals);
        for (int stage = 0; stage <= intervals; ++stage)
        {
            states[stage] = ocp_.state(stage);
            normalizeAttitude(states[stage]);
        }
        for (int stage = 0; stage < intervals; ++stage) controls[stage] = ocp_.control(stage);
        return std::make_shared<AcadosPolicy>(measurement.time, ocp_.get_interval(), std::move(states),
                                              std::move(controls), ocp_.gains());
    }

    void AcadosController::seedFromReference(const State &measured, const flight::ShootingReference &reference)
    {
        ocp_.setState(0, measured);
        for (int stage = 0; stage < ocp_.get_intervals(); ++stage)
        {
            ocp_.setControl(stage, limited(reference.controls[stage]));
            State state = reference.states[stage + 1];
            normalizeAttitude(state);
            ocp_.setState(stage + 1, state);
        }
    }

    // A single SQP-RTI iteration linearizes around the initial guess without an inner globalization loop, so open
    // shooting gaps degrade the linearization. Rolling the shifted controls forward from the measured state closes
    // every interval defect prior to linearization.
    void AcadosController::seedFromPrevious(const State &measured, const flight::ShootingReference &reference,
                                            double elapsed)
    {
        const int intervals = ocp_.get_intervals();
        std::vector<Control> previous(intervals);
        for (int stage = 0; stage < intervals; ++stage) previous[stage] = ocp_.control(stage);
        const auto shift = flight::intervalShift(elapsed / ocp_.get_interval());

        State state = measured;
        ocp_.setState(0, state);
        for (int stage = 0; stage < intervals; ++stage)
        {
            Control control = reference.controls[stage];
            flight::shiftControl(previous, stage, shift, control);
            control = limited(control);
            ocp_.setControl(stage, control);
            state = integrate(state, control);
            ocp_.setState(stage + 1, state);
        }
    }

    State AcadosController::integrate(State state, const Control &control) const
    {
        const double step = ocp_.get_interval();
        const State k1 = stateRate(state, control, vehicle_);
        const State state2 = state + 0.5 * step * k1;
        const State k2 = stateRate(state2, control, vehicle_);
        const State state3 = state + 0.5 * step * k2;
        const State k3 = stateRate(state3, control, vehicle_);
        const State state4 = state + step * k3;
        const State k4 = stateRate(state4, control, vehicle_);
        state += step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        normalizeAttitude(state);
        return state;
    }

    Control AcadosController::limited(const Control &control) const
    {
        return control.cwiseMax(vehicle_.lower_limits).cwiseMin(vehicle_.upper_limits);
    }
} // namespace acados_mpc
