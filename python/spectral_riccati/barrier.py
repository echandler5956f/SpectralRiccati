"""Smooth softplus actuator barrier from Section VIII-B."""

import casadi as ca
import numpy as np


def softplus(z):
    # Factoring out max(z, 0) keeps log(1 + exp(z)) finite for large positive arguments.
    return ca.fmax(z, 0) + ca.log1p(ca.exp(-ca.fabs(z)))


def softplus_barrier(u, lower, upper, sharpness=100.0):
    """Evaluate sum_i sum_{sigma = +-1} log^2(1 + exp(alpha (sigma v_i - 1))) for controls scaled to v in [-1, 1]."""
    u, lower, upper = np.broadcast_arrays(np.asarray(u, dtype=object), lower, upper)
    scaled = (2 * u - upper - lower) / (upper - lower)
    return sum(softplus(sharpness * (side * v - 1))**2 for v in scaled.ravel() for side in (1, -1))
