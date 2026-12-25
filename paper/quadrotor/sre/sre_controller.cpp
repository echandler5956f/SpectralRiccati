#include "sre_controller.hpp"

#include "dual_quaternion_state.hpp"
#include "tracking_constants.hpp"

#include <cmath>
#include <cstddef>
#include <utility>

#include <Eigen/Core>

namespace sre_mpc
{
    using namespace sre::quadrotor;

    namespace
    {
        // Section VIII-B fixes rho = 2 retained Legendre modes and s_j = 16 recursion stages on each lattice view.
        constexpr int kResolution = 2;
        constexpr int kDepth = 16;

        ControllerSettings solverSettings(const flight::Timing &timing, int stages)
        {
            constexpr double kGainSpacing = 1e-3;
            ControllerSettings settings;
            settings.stages = stages;
            settings.horizon = timing.horizon;
            settings.gain_spacing = kGainSpacing;
            settings.gain_samples = static_cast<int>(std::ceil(timing.plan_lifetime / kGainSpacing)) + 1;
            return settings;
        }

        class SrePolicy final : public flight::Policy
        {
        public:
            SrePolicy(FeedbackPolicy policy, double command_period)
                : Policy(policy.get_start()), policy_(std::move(policy)), command_period_(command_period)
            {
            }

            flight::Control command(double time, const flight::Measurement &latest) const override
            {
                const auto control = policy_.command(time, time + command_period_, latest.time, encode(latest.state));
                return Eigen::Map<const flight::Control>(control.data());
            }

        private:
            FeedbackPolicy policy_;
            double command_period_;
        };
    } // namespace

    SreController::SreController(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights,
                                 const flight::Timing &timing, int stages)
        : horizon_(timing.horizon), command_period_(timing.command_period), window_(stages),
          solver_(makeRtiController(kResolution, kDepth, ChainForm::RiccatiKalman, trackingConstants(vehicle, weights),
                                    solverSettings(timing, stages), window_))
    {
        warmUp(vehicle);
    }

    void SreController::warmUp(const flight::Vehicle &vehicle)
    {
        flight::State hover = flight::State::Zero();
        hover(flight::kAttitude + 3) = 1.0;
        const DualQuaternionState state = encode(hover);
        const flight::Control control{vehicle.mass * vehicle.gravity_world.norm(), 0.0, 0.0, 0.0};
        for (std::size_t i = 0; i < window_.get_nodes().size(); ++i)
            window_.set(static_cast<int>(i), state.data(), control.data());
        window_.setBoundary(state.data());
        solver_->tick(0.0, state);
        solver_->start();
    }

    std::shared_ptr<const flight::Policy> SreController::plan(const flight::Measurement &measurement,
                                                              const flight::Reference &reference)
    {
        // Chaining reference signs forward keeps the horizon on one sheet while the measured state aligns with the
        // first node rather than the far boundary.
        const auto encodedNext = [](const flight::State &state, const std::optional<DualQuaternionState> &previous)
        { return previous ? encodeNear(state, *previous) : encode(state); };
        std::optional<DualQuaternionState> first, previous;
        const auto &nodes = window_.get_nodes();
        for (std::size_t i = 0; i < nodes.size(); ++i)
        {
            const flight::ReferencePoint point = reference.at(measurement.time + horizon_ * nodes[i]);
            const DualQuaternionState state = encodedNext(point.state(), previous);
            window_.set(static_cast<int>(i), state.data(), point.control().data());
            if (!first) first = state;
            previous = state;
        }
        window_.setBoundary(encodedNext(reference.at(measurement.time + horizon_).state(), previous).data());

        RtiTick tick = solver_->tick(measurement.time, encodedNext(measurement.state, first));
        krylov_steps_ = tick.krylov_steps;
        return std::make_shared<SrePolicy>(std::move(tick.policy), command_period_);
    }
} // namespace sre_mpc
