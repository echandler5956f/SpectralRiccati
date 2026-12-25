#pragma once

#include "../../flight/vehicle/rigid_body.hpp"

#include <crocoddyl/core/actuation-base.hpp>
#include <crocoddyl/multibody/states/multibody.hpp>

#include <memory>
#include <ostream>

namespace crocoddyl_mpc
{
    class QuadrotorActuation final : public crocoddyl::ActuationModelAbstract
    {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        using Base = crocoddyl::ActuationModelAbstract;
        using Data = crocoddyl::ActuationDataAbstract;
        using VectorXs = Eigen::VectorXd;

        QuadrotorActuation(const std::shared_ptr<crocoddyl::StateMultibody> &state, const flight::Vehicle &vehicle);

        void calc(const std::shared_ptr<Data> &data, const Eigen::Ref<const VectorXs> &x,
                  const Eigen::Ref<const VectorXs> &u) override;
        void calcDiff(const std::shared_ptr<Data> &data, const Eigen::Ref<const VectorXs> &x,
                      const Eigen::Ref<const VectorXs> &u) override;
        void commands(const std::shared_ptr<Data> &data, const Eigen::Ref<const VectorXs> &x,
                      const Eigen::Ref<const VectorXs> &tau) override;
        void print(std::ostream &os) const override;

        std::shared_ptr<crocoddyl::ActuationModelBase> cloneAsDouble() const override;
        std::shared_ptr<crocoddyl::ActuationModelBase> cloneAsFloat() const override { return nullptr; }

    private:
        flight::RigidBody body_;
    };
} // namespace crocoddyl_mpc
