#include "tracking_constants.hpp"

#include "quadrotor/model/tracking_cost.cuh"

#include <stdexcept>

#include <Eigen/Dense>

namespace sre_mpc
{
    using namespace sre::quadrotor;

    namespace
    {
        // Ambient R^8 dual-quaternion coordinates add unit-norm and Study-quadric penalties alongside the smooth
        // softplus actuator barrier of Section VIII-B.
        constexpr double kUnitNormWeight = 1.0;
        constexpr double kStudyConditionWeight = 1.0;
        constexpr double kBarrierSharpness = 100.0;

        using RowMajor3 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;

        void setAxes(double (&weight)[StateSize * StateSize], int row, double value)
        {
            for (int k = row; k < row + 3; ++k) weight[k * (StateSize + 1)] = value;
        }
    } // namespace

    Constants trackingConstants(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights)
    {
        if (!vehicle.drag_linear_body.isZero(0.0) || !vehicle.drag_quadratic_body.isZero(0.0))
            throw std::invalid_argument("SRE's model has no drag");
        Constants constants{};
        constants.mass = vehicle.mass;
        Eigen::Map<RowMajor3>(constants.inertia) = vehicle.inertia;
        Eigen::Map<RowMajor3>(constants.inertia_inverse) = vehicle.inertia.inverse();
        Eigen::Map<Eigen::Vector3d>(constants.gravity_world) = vehicle.gravity_world;
        Eigen::Map<Eigen::Vector3d>(constants.thrust_axis_body) = vehicle.thrust_axis_body;
        constants.quaternion_stabilization_gain = vehicle.quaternion_gain;

        for (auto *weight : {&constants.state_weight, &constants.boundary_weight})
        {
            setAxes(*weight, PositionRow, weights.position);
            setAxes(*weight, RotationRow, weights.attitude);
            setAxes(*weight, VelocityRow, weights.velocity);
            setAxes(*weight, RateRow, weights.body_rate);
            (*weight)[NormRow * (StateSize + 1)] = kUnitNormWeight;
            (*weight)[StudyRow * (StateSize + 1)] = kStudyConditionWeight;
        }
        constants.command_weight[Thrust * (ControlSize + 1)] = weights.thrust;
        for (int k = Moment; k < ControlSize; ++k) constants.command_weight[k * (ControlSize + 1)] = weights.moment;
        constants.softplus_alpha = kBarrierSharpness;
        Eigen::Map<Eigen::Vector4d>(constants.control_lower_bounds) = vehicle.lower_limits;
        Eigen::Map<Eigen::Vector4d>(constants.control_upper_bounds) = vehicle.upper_limits;
        return constants;
    }
} // namespace sre_mpc
