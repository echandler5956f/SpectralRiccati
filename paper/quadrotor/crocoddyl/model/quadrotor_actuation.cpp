#include "quadrotor_actuation.hpp"

namespace crocoddyl_mpc
{
    QuadrotorActuation::QuadrotorActuation(const std::shared_ptr<crocoddyl::StateMultibody> &state,
                                           const flight::Vehicle &vehicle)
        : Base(state, 4), body_(vehicle)
    {
    }

    void QuadrotorActuation::calc(const std::shared_ptr<Data> &data, const Eigen::Ref<const VectorXs> &x,
                                  const Eigen::Ref<const VectorXs> &u)
    {
        const flight::Vehicle &vehicle = body_.get_vehicle();
        const Eigen::Vector3d velocity = x.segment<3>(flight::kVelocity);
        data->tau.head<3>() = u(0) * vehicle.thrust_axis_body + vehicle.mass * body_.drag(velocity);
        data->tau.tail<3>() = u.tail<3>();
    }

    void QuadrotorActuation::calcDiff(const std::shared_ptr<Data> &data, const Eigen::Ref<const VectorXs> &x,
                                      const Eigen::Ref<const VectorXs> &)
    {
        const flight::Vehicle &vehicle = body_.get_vehicle();
        const Eigen::Vector3d velocity = x.segment<3>(flight::kVelocity);
        data->dtau_dx.setZero();
        data->dtau_du.setZero();
        // Pinocchio's 12-dimensional free-flyer tangent places body linear velocity in columns 6 through 8 after the
        // six SE(3) pose coordinates.
        data->dtau_dx.block<3, 3>(0, 6) = vehicle.mass * body_.dragJacobian(velocity);
        data->dtau_du.block<3, 1>(0, 0) = vehicle.thrust_axis_body;
        data->dtau_du.block<3, 3>(3, 1).setIdentity();
    }

    void QuadrotorActuation::commands(const std::shared_ptr<Data> &data, const Eigen::Ref<const VectorXs> &x,
                                      const Eigen::Ref<const VectorXs> &tau)
    {
        const flight::Vehicle &vehicle = body_.get_vehicle();
        const Eigen::Vector3d velocity = x.segment<3>(flight::kVelocity);
        const Eigen::Vector3d drag_force = vehicle.mass * body_.drag(velocity);
        data->u(0) = vehicle.thrust_axis_body.dot(tau.head<3>() - drag_force);
        data->u.tail<3>() = tau.tail<3>();
    }

    void QuadrotorActuation::print(std::ostream &os) const { os << "QuadrotorActuation"; }

    std::shared_ptr<crocoddyl::ActuationModelBase> QuadrotorActuation::cloneAsDouble() const
    {
        return std::make_shared<QuadrotorActuation>(*this);
    }
} // namespace crocoddyl_mpc
