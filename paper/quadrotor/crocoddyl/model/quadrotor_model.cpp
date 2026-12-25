#include "quadrotor_model.hpp"

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/multibody/joint/joint-free-flyer.hpp>

namespace crocoddyl_mpc
{
    QuadrotorModel::QuadrotorModel(const flight::Vehicle &vehicle) : pinocchio(std::make_shared<pinocchio::Model>())
    {
        namespace pin = ::pinocchio;
        pinocchio->gravity.linear() = vehicle.gravity_world;
        pinocchio->gravity.angular().setZero();
        const pin::JointIndex joint =
            pinocchio->addJoint(0, pin::JointModelFreeFlyer(), pin::SE3::Identity(), "free_flyer");
        const pin::FrameIndex joint_frame = pinocchio->addJointFrame(joint);
        pinocchio->appendBodyToJoint(joint, pin::Inertia(vehicle.mass, Eigen::Vector3d::Zero(), vehicle.inertia),
                                     pin::SE3::Identity());
        body_frame = pinocchio->addBodyFrame("body", joint, pin::SE3::Identity(), static_cast<int>(joint_frame));
        state = std::make_shared<crocoddyl::StateMultibody>(pinocchio);
    }

    Eigen::Quaterniond attitudeOf(const Eigen::Ref<const Eigen::VectorXd> &state)
    {
        Eigen::Quaterniond attitude(state(6), state(3), state(4), state(5));
        attitude.normalize();
        return attitude;
    }

    flight::State unitState(const Eigen::Ref<const Eigen::VectorXd> &state)
    {
        flight::State unit = state;
        unit.segment<4>(flight::kAttitude) = attitudeOf(state).coeffs();
        return unit;
    }

    Eigen::VectorXd solverState(const flight::State &state) { return unitState(unitState(state)); }
} // namespace crocoddyl_mpc
