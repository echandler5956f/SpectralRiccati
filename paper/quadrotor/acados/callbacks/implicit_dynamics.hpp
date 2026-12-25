#pragma once

#include "../../flight/vehicle/vehicle.hpp"
#include "../model/quadrotor_ode.hpp"
#include "external_function.hpp"
#include "linearize.hpp"

#include <Eigen/Core>

namespace acados_mpc
{
    struct ImplicitDynamics
    {
        using State = flight::State;
        using Control = flight::Control;

        explicit ImplicitDynamics(const flight::Vehicle &vehicle)
            : vehicle(vehicle), value(evaluateValue, this), value_state_jacobian(evaluateValueStateJacobian, this),
              jacobians(evaluateJacobians, this)
        {
        }
        ImplicitDynamics(const ImplicitDynamics &) = delete;
        ImplicitDynamics &operator=(const ImplicitDynamics &) = delete;

        Linearization<13> linearization(const State &state, const Control &control) const
        {
            return linearize(state, control, [this](const auto &x, const auto &u) { return stateRate(x, u, vehicle); });
        }

        static State readState(void *input)
        {
            const auto *vector = static_cast<blasfeo_dvec *>(input);
            State state;
            for (int index = 0; index < 13; ++index) state(index) = BLASFEO_DVECEL(vector, index);
            return state;
        }

        static Eigen::Map<const Control> readControl(void *input)
        {
            return Eigen::Map<const Control>(static_cast<double *>(input));
        }

        static void writeResidual(void *output, const State &residual)
        {
            auto *slice = static_cast<blasfeo_dvec_args *>(output);
            for (int index = 0; index < 13; ++index) BLASFEO_DVECEL(slice->x, slice->xi + index) = residual(index);
        }

        static void writeStateJacobians(void **outputs, const Eigen::Matrix<double, 13, 13> &rate_jacobian)
        {
            auto *in_state = static_cast<blasfeo_dmat *>(outputs[0]);
            auto *in_rate = static_cast<blasfeo_dmat *>(outputs[1]);
            for (int row = 0; row < 13; ++row)
                for (int column = 0; column < 13; ++column)
                {
                    BLASFEO_DMATEL(in_state, row, column) = -rate_jacobian(row, column);
                    BLASFEO_DMATEL(in_rate, row, column) = row == column ? 1.0 : 0.0;
                }
        }

        static void evaluateValue(void *self, ext_fun_arg_t *, void **inputs, ext_fun_arg_t *, void **outputs)
        {
            const auto state = readState(inputs[0]);
            const auto rate = readSlice<State>(inputs[1]);
            const auto control = readControl(inputs[2]);
            writeResidual(outputs[0],
                          rate - stateRate<double>(state, control, ownerOf<ImplicitDynamics>(self).vehicle));
        }

        static void evaluateValueStateJacobian(void *self, ext_fun_arg_t *, void **inputs, ext_fun_arg_t *,
                                               void **outputs)
        {
            const auto rate = readSlice<State>(inputs[1]);
            const auto at = ownerOf<ImplicitDynamics>(self).linearization(readState(inputs[0]), readControl(inputs[2]));
            writeResidual(outputs[0], rate - at.value);
            writeStateJacobians(outputs + 1, at.state_jacobian);
        }

        static void evaluateJacobians(void *self, ext_fun_arg_t *, void **inputs, ext_fun_arg_t *, void **outputs)
        {
            const auto at = ownerOf<ImplicitDynamics>(self).linearization(readState(inputs[0]), readControl(inputs[2]));
            writeStateJacobians(outputs, at.state_jacobian);
            auto *in_control = static_cast<blasfeo_dmat *>(outputs[2]);
            for (int row = 0; row < 13; ++row)
                for (int column = 0; column < 4; ++column)
                    BLASFEO_DMATEL(in_control, row, column) = -at.control_jacobian(row, column);
        }

        flight::Vehicle vehicle;
        ExternalFunction value;
        ExternalFunction value_state_jacobian;
        ExternalFunction jacobians;
    };
} // namespace acados_mpc
