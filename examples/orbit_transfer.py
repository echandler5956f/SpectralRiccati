#!/usr/bin/env python3
"""Solve the 775.6-revolution low-thrust orbital transfer of Section VIII-A on a single global polynomial.

Outer SQP iterations stay fixed at six across resolutions while inner GMRES counts shrink by Theorem 5, so recovering
nine digits of J* costs less wall time than recovering two.
"""

import numpy as np

import spectral_riccati as sre

HORIZON = 12_000.0
THRUST = 5e-5
REFERENCE_OBJECTIVE = 2.535084846690e-4  # Reference optimum J* from 128-bit indirect shooting.


def dynamics(x, u):
    r, vr, vt, theta = x
    return [vr, vt**2 / r - 1 / r**2 + THRUST * np.sin(u[0]), -vr * vt / r + THRUST * np.cos(u[0]), vt / r]


def running_cost(x, u):
    return 0.1 / HORIZON * (1 - np.cos(u[0]))


def terminal_cost(x):
    r, vr, vt, theta = x
    return 0.5 * ((r / 6 - 1)**2 + vr**2 + (np.sqrt(6) * vt - 1)**2)


def main():
    transfer = sre.Problem(states=4, controls=1, dynamics=dynamics, running_cost=running_cost,
                           terminal_cost=terminal_cost)
    start = [1, 0, 1, 0]
    coast = sre.rollout(transfer, start, HORIZON)
    print(f"{'stages':>9}{'time [ms]':>11}{'error of J*':>13}  Krylov steps of each QP")
    for exponent in range(12, 19):
        # Above 2^16 stages GMRES converges in at most one step per QP, so we avoid preallocating a 50-vector basis.
        restart = 50 if exponent <= 16 else 4
        solution = sre.solve(transfer, start, HORIZON, 2**exponent, guess=coast, krylov_cycle_length=restart)
        error = abs(solution.objective / REFERENCE_OBJECTIVE - 1)
        print(f"{2**exponent:>9,}{1e3 * solution.solve_seconds:>11.1f}{error:>13.1e}  {solution.krylov_steps}")


if __name__ == "__main__":
    main()
