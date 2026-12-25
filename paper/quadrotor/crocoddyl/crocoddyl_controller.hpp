#pragma once

#include "../flight/control/controller.hpp"
#include "../flight/problem.hpp"
#include "ocp/tracking_problem.hpp"

#include <crocoddyl/core/solvers/box-fddp.hpp>

#include <memory>

namespace crocoddyl_mpc
{
    // The Crocoddyl baseline of Section VIII-B executes one Box-FDDP step per replan across N RK4 shooting intervals
    // under quadratic control polynomials. Backward-pass Riccati gains close the 10 kHz feedback loop on the state
    // manifold between replans.
    class CrocoddylController final : public flight::Controller
    {
    public:
        CrocoddylController(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights,
                            const flight::Timing &timing, int intervals);

        std::shared_ptr<const flight::Policy> plan(const flight::Measurement &measurement,
                                                   const flight::Reference &reference) override;

    private:
        double horizon_;
        double interval_;
        TrackingProblem problem_;
        crocoddyl::SolverBoxFDDP solver_;
        bool planned_ = false;
        double planned_at_ = 0.0;
    };
} // namespace crocoddyl_mpc
