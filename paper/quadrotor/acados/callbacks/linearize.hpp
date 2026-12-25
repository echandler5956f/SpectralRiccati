#pragma once

#include <Eigen/Core>
#include <unsupported/Eigen/AutoDiff>

#include <type_traits>

namespace acados_mpc
{
    template <int Rows>
    struct Linearization
    {
        Eigen::Matrix<double, Rows, 1> value;
        Eigen::Matrix<double, Rows, 13> state_jacobian;
        Eigen::Matrix<double, Rows, 4> control_jacobian;
    };

    template <typename Function>
    auto linearize(const Eigen::Matrix<double, 13, 1> &state, const Eigen::Matrix<double, 4, 1> &control,
                   const Function &function)
    {
        constexpr int Nx = 13, Nu = 4;
        using Derivatives = Eigen::Matrix<double, Nx + Nu, 1>;
        using AutoDiff = Eigen::AutoDiffScalar<Derivatives>;
        Eigen::Matrix<AutoDiff, Nx, 1> state_ad;
        Eigen::Matrix<AutoDiff, Nu, 1> control_ad;
        for (int index = 0; index < Nx; ++index)
        {
            state_ad(index).value() = state(index);
            state_ad(index).derivatives() = Derivatives::Unit(index);
        }
        for (int index = 0; index < Nu; ++index)
        {
            control_ad(index).value() = control(index);
            control_ad(index).derivatives() = Derivatives::Unit(Nx + index);
        }
        const auto output = function(state_ad, control_ad);
        constexpr int Rows = std::remove_cvref_t<decltype(output)>::RowsAtCompileTime;
        Linearization<Rows> result;
        for (int row = 0; row < Rows; ++row)
        {
            result.value(row) = output(row).value();
            result.state_jacobian.row(row) = output(row).derivatives().template head<Nx>().transpose();
            result.control_jacobian.row(row) = output(row).derivatives().template tail<Nu>().transpose();
        }
        return result;
    }
} // namespace acados_mpc
