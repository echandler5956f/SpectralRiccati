#pragma once

#include <crocoddyl/core/residual-base.hpp>
#include <crocoddyl/multibody/states/multibody.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <memory>
#include <ostream>

namespace crocoddyl_mpc
{
    // Pinocchio's free-flyer velocities are expressed in the current body frame, so matching the Section VIII-B
    // objective requires transporting linear and angular rates into the reference frame via R_ref^T R before
    // differencing.
    class TransportedVelocityResidual final : public crocoddyl::ResidualModelAbstract
    {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        using Base = crocoddyl::ResidualModelAbstract;
        using Data = crocoddyl::ResidualDataAbstract;
        using VectorXs = Eigen::VectorXd;

        explicit TransportedVelocityResidual(const std::shared_ptr<crocoddyl::StateMultibody> &state);

        void setReference(const Eigen::Quaterniond &attitude, const Eigen::Vector3d &velocity,
                          const Eigen::Vector3d &body_rate);

        void calc(const std::shared_ptr<Data> &data, const Eigen::Ref<const VectorXs> &x,
                  const Eigen::Ref<const VectorXs> &u) override;
        void calcDiff(const std::shared_ptr<Data> &data, const Eigen::Ref<const VectorXs> &x,
                      const Eigen::Ref<const VectorXs> &u) override;
        void print(std::ostream &os) const override;

    private:
        Eigen::Matrix3d reference_rotation_transpose_ = Eigen::Matrix3d::Identity();
        Eigen::Vector3d reference_velocity_ = Eigen::Vector3d::Zero();
        Eigen::Vector3d reference_body_rate_ = Eigen::Vector3d::Zero();
    };
} // namespace crocoddyl_mpc
