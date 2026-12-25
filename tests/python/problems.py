"""Reference optimal control problems with closed-form or ODE-verified solutions for Python package tests."""

import numpy as np
from scipy.integrate import solve_ivp

import spectral_riccati as sre

ORBIT_HORIZON, ORBIT_THRUST = 12_000.0, 5e-5


def orbit_transfer():
    def dynamics(x, u):
        r, vr, vt, _ = x
        return [vr, vt**2 / r - 1 / r**2 + ORBIT_THRUST * np.sin(u[0]), -vr * vt / r + ORBIT_THRUST * np.cos(u[0]),
                vt / r]

    return sre.Problem(4, 1, dynamics, lambda x, u: 0.2 / ORBIT_HORIZON * np.sin(u[0] / 2)**2,
                       lambda x: 0.5 * ((x[0] / 6 - 1)**2 + x[1]**2 + (np.sqrt(6) * x[2] - 1)**2),
                       control_curvature_floor=0.01 / ORBIT_HORIZON)


def pendulums(count):
    return sre.Problem(2 * count, count,
                       lambda x, u: np.concatenate([x[count:], np.sin(x[:count]) - 0.15 * x[count:] + u]),
                       lambda x, u: 2 * np.sum(1 - np.cos(x[:count])) + 2 * x[count:] @ x[count:] + 0.08 * u @ u,
                       lambda x: 5 * x @ x)


class ScalarRegulator:
    """Unstable scalar regulator of Section V-A, whose closed-form Riccati gain (30) has off-axis complex poles."""

    horizon = 3.0
    conjugate_point = 1 - (np.arctanh(1 / np.sqrt(2)) + 0.5j * np.pi) / (3 * np.sqrt(2))

    @staticmethod
    def problem():
        return sre.Problem(1, 1, lambda x, u: x + u, lambda x, u: (x @ x + u @ u) / 2, lambda x: 0)

    @staticmethod
    def gain(c):
        alpha = 3 * np.sqrt(2) * (1 - c)
        return -np.sinh(alpha) / (np.sqrt(2) * np.cosh(alpha) - np.sinh(alpha))


class LinearQuadratic:
    """Time-varying LQ benchmark exercising all blocks of (2) against DOP853 integration of (32)."""

    horizon = 4.0
    a = np.array([[0, 1, 0], [-1, -0.2, 0.5], [0, 0.3, -0.4]])
    a_varying = np.array([[0, 0.2, 0], [0.1, 0, 0], [0, 0, 0.3]])
    b = np.array([[0, 0.1], [1, 0], [0, 1]])
    q, q_terminal = np.diag([2, 1, 0.5]), np.diag([1.0, 0, 3])
    r, s = np.array([[1, 0.2], [0.2, 0.8]]), np.array([[0.3, 0], [0.1, 0.2], [0, 0.4]])

    def problem(self):
        return sre.Problem(3, 2, lambda x, u, p: (self.a + p[0] * self.a_varying) @ x + self.b @ u,
                           lambda x, u, p: x @ self.q @ x / 2 + x @ self.s @ u + u @ self.r @ u / 2,
                           lambda x, p: x @ self.q_terminal @ x / 2, parameters=1)

    @staticmethod
    def parameters(t):
        return np.sin(t)[None]

    def gain_of(self, value):
        return -np.linalg.solve(self.r, self.b.T @ value + self.s.T)

    def gains(self, times):
        def rate(t, flat):
            value = flat.reshape(3, 3)
            a = self.a + np.sin(t) * self.a_varying
            return -(a.T @ value + value @ a + self.q + (value @ self.b + self.s) @ self.gain_of(value)).ravel()

        value = solve_ivp(rate, (self.horizon, 0), self.q_terminal.ravel(), method="DOP853", rtol=1e-13, atol=1e-13,
                          dense_output=True).sol
        return np.stack([self.gain_of(value(t).reshape(3, 3)) for t in times])
