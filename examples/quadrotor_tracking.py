#!/usr/bin/env python3
"""Closed-loop 1 kHz receding-horizon Lissajous tracking for a 13-state rigid-body quadrotor, after Section VIII-B.

Each millisecond tick advances a 1 s horizon with one Gauss-Newton SQP step subject to the smooth softplus actuator
barrier. Between replans, the rational HJB gain chart (49) closes the feedback loop at 10 kHz. This standalone Python
script uses a 13-state unit-quaternion model, whereas the C++ paper benchmark in paper/quadrotor/ uses an equivalent
14-state unit dual-quaternion representation.
"""

import argparse
import time

import casadi as ca
import numpy as np

import spectral_riccati as sre

MASS, GRAVITY = 0.875, np.array([0, 0, -9.80665])
INERTIA = np.array([3.94e-3, 4.17e-3, 2.82e-3])
LOWER, UPPER = np.array([0, -2.6, -2.6, -0.35]), np.array([60, 2.6, 2.6, 0.35])

HORIZON, STAGES = 1.0, 64
PERIOD = 3.0
PLAN_PERIOD, COMMAND_PERIOD = 1e-3, 1e-4


def multiply(p, q):
    """Form the Hamilton product of two scalar-first quaternions (w, x, y, z)."""
    (w, a, b, c), (s, x, y, z) = p, q
    return np.array([w * s - a * x - b * y - c * z, w * x + a * s + b * z - c * y,
                     w * y - a * z + b * s + c * x, w * z + a * y - b * x + c * s])


def conjugate(q):
    return q * np.array([1, -1, -1, -1])


def rotate(q, v):
    return multiply(multiply(q, [0, *v]), conjugate(q))[1:]


def flat_reference():
    """Construct the exact zero-yaw state and control trajectory for the Lissajous curve by differential flatness.

    Differentiating position through snap determines the dynamically feasible thrust, attitude, body rates, and
    torques along the curve.
    """
    t = ca.SX.sym("t")

    def rate(x):
        return np.array(ca.vertsplit(ca.jacobian(ca.vertcat(*x), t)))

    phase = 2 * np.pi * t / PERIOD
    position = [-4 * ca.cos(phase), 0.8 * ca.sin(2 * phase), 1.5 + 0.5 * ca.sin(phase)]
    velocity = rate(position)
    x, y, z = force = MASS * (rate(velocity) - GRAVITY)
    pitch, roll = ca.atan2(x, z), -ca.atan2(y, ca.hypot(x, z))
    attitude = multiply([ca.cos(pitch / 2), 0, ca.sin(pitch / 2), 0], [ca.cos(roll / 2), ca.sin(roll / 2), 0, 0])
    rates = 2 * multiply(conjugate(attitude), rate(attitude))[1:]
    moments = INERTIA * rate(rates) + np.cross(rates, INERTIA * rates)
    flight = ca.Function("flight", [t], [ca.vertcat(*position, *velocity, *attitude, *rates, ca.sqrt(force @ force),
                                                    *moments)])
    return lambda times: np.asarray(flight(np.reshape(times, (1, -1))))


def dynamics(x, u, p=None):
    """Evaluate rigid-body rates for world position, world velocity, unit quaternion (w, x, y, z), and body rates."""
    velocity, attitude, rates = x[3:6], x[6:10], x[10:]
    acceleration = rotate(attitude, [0, 0, u[0] / MASS]) + GRAVITY
    spin = multiply(attitude, [0, *rates]) / 2 + (1 - attitude @ attitude) * attitude
    angular_acceleration = (u[1:] - np.cross(rates, INERTIA * rates)) / INERTIA
    return np.concatenate([velocity, acceleration, spin, angular_acceleration])


def state_cost(x, p):
    position, velocity = x[:3] - p[:3], x[3:6] - p[3:6]
    rotation = 2 * multiply(conjugate(p[6:10]), x[6:10])[1:]
    rates = rotate(x[6:10], x[10:]) - rotate(p[6:10], p[10:13])
    return (250 * position @ position + 2.5 * velocity @ velocity + 5 * rotation @ rotation + 5 * rates @ rates) / 2


def running_cost(x, u, p):
    effort = np.array([1, 500, 500, 500]) @ (u - p[13:])**2 / 2
    return state_cost(x, p) + effort + sre.softplus_barrier(u, LOWER, UPPER)


def rk4(x, u, h):
    k1 = dynamics(x, u)
    k2 = dynamics(x + h / 2 * k1, u)
    k3 = dynamics(x + h / 2 * k2, u)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + dynamics(x + h * k3, u))


def fly(duration=PERIOD, device="gpu", threads=1):
    """Simulate closed-loop 1 kHz replanning and return position errors, replan times, and final Krylov count."""
    # Passing curvature="cost" drops dynamics second derivatives to form the Gauss-Newton SQP-RTI Hessian.
    problem = sre.Problem(states=13, controls=4, parameters=17, dynamics=dynamics, running_cost=running_cost,
                          terminal_cost=state_cost, curvature="cost")
    reference = flat_reference()
    controller = sre.Controller(problem, HORIZON, STAGES, guess=lambda t: np.split(reference(t), [13]), device=device,
                                threads=threads)
    x = reference(0.0)[:13, 0]
    solve_times, errors = [], []
    for k in range(round(duration / PLAN_PERIOD)):
        t = k * PLAN_PERIOD
        began = time.perf_counter()
        policy = controller.plan(t, x, reference)
        solve_times.append(time.perf_counter() - began)
        for j in range(round(PLAN_PERIOD / COMMAND_PERIOD)):
            now = t + j * COMMAND_PERIOD
            x = rk4(x, np.clip(policy(now, x, hold=COMMAND_PERIOD), LOWER, UPPER), COMMAND_PERIOD)
        errors.append(x[:3] - reference(t + PLAN_PERIOD)[:3, 0])
    return np.linalg.norm(errors, axis=1), solve_times, controller.krylov_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="gpu", choices=sre.solver.DEVICES)
    parser.add_argument("--threads", type=int, default=1, help="worker threads for CPU execution")
    errors, solve_times, krylov_steps = fly(**vars(parser.parse_args()))
    print(f"position RMSE {1e9 * np.sqrt(np.mean(np.square(errors))):.1f} nm, median replan "
          f"{1e3 * np.median(solve_times[1:]):.2f} ms, {krylov_steps} Krylov steps in the last QP")


if __name__ == "__main__":
    main()
