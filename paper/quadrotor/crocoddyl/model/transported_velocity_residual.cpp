#include "transported_velocity_residual.hpp"

#include "../../flight/vehicle/skew.hpp"
#include "quadrotor_model.hpp"

namespace crocoddyl_mpc
{
    TransportedVelocityResidual::TransportedVelocityResidual(const std::shared_ptr<crocoddyl::StateMultibody> &state)
        : Base(state, 6, kControls, true, true, false)
    {
    }

    void TransportedVelocityResidual::setReference(const Eigen::Quaterniond &attitude, const Eigen::Vector3d &velocity,
                                                   const Eigen::Vector3d &body_rate)
    {
        reference_rotation_transpose_ = attitude.normalized().toRotationMatrix().transpose();
        reference_velocity_ = velocity;
        reference_body_rate_ = body_rate;
    }

    void TransportedVelocityResidual::calc(const std::shared_ptr<Data> &data, const Eigen::Ref<const VectorXs> &x,
                                           const Eigen::Ref<const VectorXs> &)
    {
        const Eigen::Matrix3d transport = reference_rotation_transpose_ * attitudeOf(x).toRotationMatrix();
        data->r.head<3>() = transport * x.segment<3>(flight::kVelocity) - reference_velocity_;
        data->r.tail<3>() = transport * x.segment<3>(flight::kBodyRate) - reference_body_rate_;
    }

    // Under Pinocchio's right SO(3) tangent perturbation R Exp(dtheta), differentiating R_ref^T R v with respect to
    // dtheta in tangent columns 3 through 5 yields -R_ref^T R [v]_x.
    void TransportedVelocityResidual::calcDiff(const std::shared_ptr<Data> &data, const Eigen::Ref<const VectorXs> &x,
                                               const Eigen::Ref<const VectorXs> &)
    {
        const Eigen::Matrix3d transport = reference_rotation_transpose_ * attitudeOf(x).toRotationMatrix();
        data->Rx.setZero();
        data->Ru.setZero();
        data->Rx.block<3, 3>(0, 3) = -transport * flight::skew(x.segment<3>(flight::kVelocity));
        data->Rx.block<3, 3>(3, 3) = -transport * flight::skew(x.segment<3>(flight::kBodyRate));
        data->Rx.block<3, 3>(0, 6) = transport;
        data->Rx.block<3, 3>(3, 9) = transport;
    }

    void TransportedVelocityResidual::print(std::ostream &os) const { os << "TransportedVelocityResidual"; }
} // namespace crocoddyl_mpc
