"""Dynamically consistent initial-guess generation by forward ODE integration."""

import numpy as np
from scipy.integrate import solve_ivp


def rollout(problem, initial_state, horizon, control=None, parameters=None, tolerance=1e-12):
    """Return an initial-guess callable for solve by integrating the dynamics under control(t), defaulting to u = 0."""
    dynamics = problem.dynamics_function
    controls = control or (lambda t: np.zeros((problem.controls, np.size(t))))
    values = parameters or (lambda t: np.zeros((0, np.size(t))))

    def rates(t, states):
        t = np.atleast_1d(t)
        return np.asarray(dynamics(states, controls(t), values(t)))

    def guess(times):
        states = solve_ivp(lambda t, x: rates(t, x)[:, 0], (0, horizon), initial_state, method="DOP853",
                           t_eval=times, rtol=tolerance, atol=tolerance).y
        return rates(times, states), controls(times)

    return guess
