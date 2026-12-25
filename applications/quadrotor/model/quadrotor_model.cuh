#pragma once

#include "quaternion.cuh"

#include <limits>

namespace sre::quadrotor
{
    // Section VIII-B models the 6-DOF quadrotor in a 14-component state. A unit dual-quaternion pose in Hamilton
    // x, y, z, w order precedes body linear velocity v and body angular rate omega.
    inline constexpr int StateSize = 14;
    inline constexpr int ControlSize = 4;
    inline constexpr int Qd = 0;
    inline constexpr int Qr = 4;
    inline constexpr int V = 8;
    inline constexpr int Omega = 11;
    inline constexpr int Thrust = 0;
    inline constexpr int Moment = 1;
    inline constexpr int PoseSize = 8;
    // Inner products within four machine epsilons lie inside floating-point roundoff of the hemisphere boundary.
    inline constexpr double kPoseSignRounding = 4 * std::numeric_limits<double>::epsilon();

    SRE_HD bool oppositePoses(const double *qr, const double *other)
    {
        double dot = 0, squared = 0, other_squared = 0;
        for (int k = 0; k < 4; ++k)
        {
            dot += qr[k] * other[k];
            squared += qr[k] * qr[k];
            other_squared += other[k] * other[k];
        }
        return dot < -kPoseSignRounding * ::sqrt(squared * other_squared);
    }

    struct Constants
    {
        double mass;
        double inertia[9];
        double inertia_inverse[9];
        double gravity_world[3];
        double thrust_axis_body[3];
        double quaternion_stabilization_gain;
        double state_weight[StateSize * StateSize];
        double command_weight[ControlSize * ControlSize];
        double boundary_weight[StateSize * StateSize];
        double softplus_alpha;
        double control_lower_bounds[ControlSize];
        double control_upper_bounds[ControlSize];
    };

    inline Constants paperConstants()
    {
        Constants c{};
        c.mass = 0.875;
        const double inertia[3] = {0.00394211, 0.00417082, 0.00281995};
        for (int k = 0; k < 3; ++k)
        {
            c.inertia[4 * k] = inertia[k];
            c.inertia_inverse[4 * k] = 1.0 / inertia[k];
        }
        c.gravity_world[2] = -9.80665;
        c.thrust_axis_body[2] = 1.0;
        c.quaternion_stabilization_gain = 1.0;
        const double state_weights[StateSize] = {250, 250, 250, 5, 5, 5, 2.5, 2.5, 2.5, 5, 5, 5, 1, 1};
        for (int k = 0; k < StateSize; ++k)
            c.state_weight[k * (StateSize + 1)] = c.boundary_weight[k * (StateSize + 1)] = state_weights[k];
        const double command_weights[ControlSize] = {1, 500, 500, 500};
        for (int k = 0; k < ControlSize; ++k) c.command_weight[k * (ControlSize + 1)] = command_weights[k];
        c.softplus_alpha = 100.0;
        const double lower[ControlSize] = {0.0, -2.6, -2.6, -0.35}, upper[ControlSize] = {60.0, 2.6, 2.6, 0.35};
        for (int k = 0; k < ControlSize; ++k)
        {
            c.control_lower_bounds[k] = lower[k];
            c.control_upper_bounds[k] = upper[k];
        }
        return c;
    }

    // Dual-quaternion rigid-body kinematics include Baumgarte stabilization of the unit-norm constraint |qr| = 1.
    template <class T>
    SRE_HD void dynamics(const Constants &c, const T *x, const T *u, T *xdot)
    {
        const T *qd = x + Qd, *qr = x + Qr, *v = x + V, *omega = x + Omega;
        const T stabilization = c.quaternion_stabilization_gain * (1.0 - squaredNorm4(qr));
        const T omega_pure[4] = {omega[0], omega[1], omega[2], T(0.0)};
        const T v_pure[4] = {v[0], v[1], v[2], T(0.0)};
        T qr_omega[4], qr_v[4], qd_omega[4];
        multiply(qr, omega_pure, qr_omega);
        multiply(qr, v_pure, qr_v);
        multiply(qd, omega_pure, qd_omega);
        for (int k = 0; k < 4; ++k)
        {
            xdot[Qr + k] = 0.5 * qr_omega[k] + stabilization * qr[k];
            xdot[Qd + k] = 0.5 * (qr_v[k] + qd_omega[k]) + stabilization * qd[k];
        }
        T gravity_body[3], omega_cross_v[3];
        rotateWorldToBody(qr, c.gravity_world, gravity_body);
        cross(omega, v, omega_cross_v);
        for (int k = 0; k < 3; ++k)
            xdot[V + k] = u[Thrust] / c.mass * c.thrust_axis_body[k] + gravity_body[k] - omega_cross_v[k];
        T momentum[3], gyroscopic[3];
        for (int r = 0; r < 3; ++r)
            momentum[r] =
                c.inertia[3 * r] * omega[0] + c.inertia[3 * r + 1] * omega[1] + c.inertia[3 * r + 2] * omega[2];
        cross(omega, momentum, gyroscopic);
        for (int r = 0; r < 3; ++r)
        {
            T acceleration = T(0.0);
            for (int k = 0; k < 3; ++k)
                acceleration = acceleration + c.inertia_inverse[3 * r + k] * (u[Moment + k] - gyroscopic[k]);
            xdot[Omega + r] = acceleration;
        }
    }
} // namespace sre::quadrotor
