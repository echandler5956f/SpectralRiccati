#pragma once

#include "../../flight/vehicle/vehicle.hpp"
#include "../model/tracking_residual.hpp"
#include "external_function.hpp"
#include "linearize.hpp"

#include <Eigen/Core>

#include <type_traits>

namespace acados_mpc
{
    inline constexpr int kTrackingRows = 12;
    inline constexpr int kRunningRows = kTrackingRows + 4;

    template <typename Scalar, int Rows>
    Eigen::Matrix<Scalar, Rows, 1>
    stageResidual(const Eigen::Matrix<Scalar, 13, 1> &state, const Eigen::Matrix<Scalar, 4, 1> &control,
                  const flight::State &reference_state, const flight::Control &reference_control)
    {
        Eigen::Matrix<Scalar, Rows, 1> residual;
        const Eigen::Matrix<Scalar, 13, 1> reference = reference_state.template cast<Scalar>();
        residual.template head<kTrackingRows>() = trackingResidual(state, reference);
        if constexpr (Rows == kRunningRows)
            residual.template tail<4>() = control - reference_control.template cast<Scalar>();
        return residual;
    }

    template <int Rows>
    struct StageCost
    {
        using State = flight::State;
        using Control = flight::Control;
        static constexpr int kControls = Rows == kRunningRows ? 4 : 0;

        StageCost() : value(evaluateValue, this), value_jacobian(evaluateValueJacobian, this) {}
        StageCost(const StageCost &) = delete;
        StageCost &operator=(const StageCost &) = delete;

        auto residual() const
        {
            return [this](const auto &state, const auto &control)
            {
                using Scalar = typename std::remove_cvref_t<decltype(state)>::Scalar;
                return stageResidual<Scalar, Rows>(state, control, reference_state, reference_control);
            };
        }

        static void evaluateValue(void *self, ext_fun_arg_t *, void **inputs, ext_fun_arg_t *, void **outputs)
        {
            const auto &stage = ownerOf<StageCost>(self);
            const auto rows = stage.residual()(readSlice<State>(inputs[0]), readSlice<Control>(inputs[1], kControls));
            auto *output = static_cast<blasfeo_dvec *>(outputs[0]);
            for (int row = 0; row < Rows; ++row) BLASFEO_DVECEL(output, row) = rows(row);
        }

        // Acados expects the nonlinear least-squares Jacobian transposed with control rows ordered ahead of state rows.
        static void evaluateValueJacobian(void *self, ext_fun_arg_t *, void **inputs, ext_fun_arg_t *, void **outputs)
        {
            const auto &stage = ownerOf<StageCost>(self);
            const auto linearization =
                linearize(readSlice<State>(inputs[0]), readSlice<Control>(inputs[1], kControls), stage.residual());
            auto *output = static_cast<blasfeo_dvec *>(outputs[0]);
            auto *jacobian = static_cast<blasfeo_dmat *>(outputs[1]);
            for (int column = 0; column < Rows; ++column)
            {
                BLASFEO_DVECEL(output, column) = linearization.value(column);
                for (int row = 0; row < kControls; ++row)
                    BLASFEO_DMATEL(jacobian, row, column) = linearization.control_jacobian(column, row);
                for (int row = 0; row < 13; ++row)
                    BLASFEO_DMATEL(jacobian, kControls + row, column) = linearization.state_jacobian(column, row);
            }
        }

        State reference_state = State::Zero();
        Control reference_control = Control::Zero();
        ExternalFunction value;
        ExternalFunction value_jacobian;
    };
} // namespace acados_mpc
