"""Unstable scalar regulator A = B = Q = R = 1, Q_f = 0 across complex time for Sections IV and V (Fig. 2).

Over horizon tau = 3, complex conjugate-point poles off [0, 1] cap polynomial gain interpolation by Proposition 1,
while the rational chart (35) recovers both the real HJB gain and its off-axis poles.
"""

import numpy as np

from collocation import legendre, zeta

HORIZON = 3.0


def exact_gain(c):
    """The closed-form Riccati solution of (30) gives the continuous-time feedback gain K^HJB(c) = -P(tau c) on real or complex c."""
    alpha = np.sqrt(2) * HORIZON * (1 - c)
    return -np.sinh(alpha) / (np.sqrt(2) * np.cosh(alpha) - np.sinh(alpha))


def conjugate_points():
    """The Riccati denominator in (30) vanishes where tanh(alpha) = sqrt(2), placing a conjugate-point pair closest to [0, 1]."""
    alpha = np.arctanh(1 / np.sqrt(2)) + .5j * np.pi * np.array([1, -1])
    return 1 - alpha / (np.sqrt(2) * HORIZON)


def spectral_riccati_value(stages, horizon):
    """Sweeping downward from degree s - 1 to 0 solves the scalar SRE (22) and closes P_0 = tau Q_breve_0 by (27).
    Each degree forms the return path from degree k + 1, updates the regulator step, and pivots the dual filter on 1 + Upsilon_k A_hat_k.
    """
    cost = drift = authority = 0.0
    for k in range(stages - 1, -1, -1):
        tau_zeta_squared = (horizon * zeta(k + 1))**2 if k < stages - 1 else 0.0
        feed, back, echo = tau_zeta_squared * cost, tau_zeta_squared * authority, tau_zeta_squared * drift - (horizon / 2 if k == 0 else 0.0)
        regulated_cost, closed_loop = 1 + feed / (1 + feed), 1 / (1 + feed)
        observation = 1 + echo * closed_loop
        cost = 1 / (observation**2 / regulated_cost + echo**2 * closed_loop + back)
        drift = (closed_loop / regulated_cost * observation + closed_loop * echo) * cost
        authority = closed_loop + closed_loop**2 / regulated_cost - drift**2 / cost
    return horizon * cost


def nodal_riccati_pair(gauss):
    """Reversing the forward covariance array gives P_i at the symmetric Gauss nodes because A = B = Q = R = 1 is self-dual."""
    covariance = np.array([spectral_riccati_value(gauss.stages, c * HORIZON) for c in gauss.nodes])
    return covariance[::-1], covariance


def interpolant(gauss, nodal):
    modes = gauss.w_inverse @ nodal
    return lambda c: sum(mode * legendre(k, c) for k, mode in enumerate(modes))


def rational_chart(gauss):
    """Projecting (P_i, Sigma_i) onto the entire coordinates X_i and Y_i of (34) forms the rational gain chart -Y^poly(c) / X^poly(c) in (35).
    Its denominator zeros approximate the complex conjugate points.
    """
    riccati, covariance = nodal_riccati_pair(gauss)
    x, y = (interpolant(gauss, values / (1 + covariance * riccati)) for values in (1.0, riccati))
    return (lambda c: -y(c) / x(c)), x


def polynomial_gain(gauss):
    """Direct Legendre interpolation through the nodal gains -P_i hits the Bernstein barrier set by the conjugate points."""
    riccati, _ = nodal_riccati_pair(gauss)
    return interpolant(gauss, -riccati)


def shooting_gain(intervals):
    """Forward-Euler multiple shooting joins interval Riccati gains linearly and continues each piece analytically across its vertical strip."""
    step = HORIZON / intervals
    value, gains = 0.0, np.zeros(intervals)
    for i in range(intervals - 1, -1, -1):
        transition = 1 + step
        curvature = step + step**2 * value
        gains[i] = -step * transition * value / curvature
        value = step + transition**2 * value - (step * transition * value)**2 / curvature

    def gain(c):
        piece = np.clip(np.floor(np.real(c) * intervals).astype(int), 0, intervals - 2)
        return gains[piece] + (gains[piece + 1] - gains[piece]) * (intervals * c - piece)

    return gain
