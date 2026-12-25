#pragma once

#include "../flight/control/controller.hpp"
#include "../flight/problem.hpp"
#include "ocp/tracking_ocp.hpp"

#include <memory>
#include <vector>

namespace acados_mpc
{
    // The Acados baseline of Section VIII-B executes one HPIPM-condensed SQP-RTI step per replan across N four-stage
    // Gauss-Legendre intervals under zero-order-hold controls. Parametric KKT sensitivities provide 10 kHz linear state
    // feedback between replans.
    class AcadosController final : public flight::Controller
    {
    public:
        AcadosController(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights,
                         const flight::Timing &timing, int intervals);

        std::shared_ptr<const flight::Policy> plan(const flight::Measurement &measurement,
                                                   const flight::Reference &reference) override;

    private:
        void seedFromReference(const State &measured, const flight::ShootingReference &reference);
        void seedFromPrevious(const State &measured, const flight::ShootingReference &reference, double elapsed);
        State integrate(State state, const Control &control) const;
        Control limited(const Control &control) const;

        flight::Vehicle vehicle_;
        double horizon_;
        TrackingOcp ocp_;
        bool planned_ = false;
        double planned_at_ = 0.0;
    };
} // namespace acados_mpc
