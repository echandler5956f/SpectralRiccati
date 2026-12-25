"""Dense Gauss-Legendre collocation of a time-invariant LQ subproblem for Sections II and III (Fig. 1).

TimeInvariantSubproblem forms the dense temporal KKT matrix (4) alongside the degree-ordered block-tridiagonal modal
matrix (14) of Theorem 1.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.linalg import block_diag


def zeta(k):
    """The coupling weight zeta_k = 1 / (2 sqrt(4k^2 - 1)) links adjacent Legendre degrees in (8)."""
    k = np.asarray(k, dtype=float)
    return 1 / (2 * np.sqrt(4 * k**2 - 1))


def legendre(degree, points):
    """The orthonormal shifted Legendre polynomial P_k(c) = sqrt(2k + 1) L_k(2c - 1) extends directly to complex normalized times."""
    points = 2 * np.asarray(points) - 1
    return np.polynomial.legendre.legval(points, np.eye(degree + 1)[degree]) * np.sqrt(2 * degree + 1)


@dataclass(frozen=True)
class Gauss:
    """An s-stage Gauss-Legendre rule on [0, 1] pairs nodes and weights with the W-transform of (7).
    Its Butcher matrix A = W X W^-1 comes from the skew-tridiagonal spectral integration matrix X in (8).
    """

    nodes: np.ndarray
    weights: np.ndarray
    w: np.ndarray
    w_inverse: np.ndarray
    butcher: np.ndarray

    @classmethod
    def of(cls, stages):
        points, weights = leggauss(stages)
        nodes, weights = (points + 1) / 2, weights / 2
        w = legvander(points, stages - 1) * np.sqrt(2 * np.arange(stages) + 1)
        w_inverse = w.T * weights
        integration = np.zeros((stages, stages))
        integration[0, 0] = .5
        k = np.arange(1, stages)
        integration[k, k - 1], integration[k - 1, k] = zeta(k), -zeta(k)
        return cls(nodes, weights, w, w_inverse, w @ integration @ w_inverse)

    @property
    def stages(self):
        return len(self.nodes)


@dataclass(frozen=True)
class TimeInvariantSubproblem:
    """This linear-quadratic subproblem collocates dx/dt = A x + B u with weights Q, R, and Q_f over [0, tau]."""

    gauss: Gauss
    horizon: float
    a: np.ndarray
    b: np.ndarray
    q: np.ndarray
    r: np.ndarray
    terminal: np.ndarray

    @property
    def n(self):
        return len(self.a)

    @property
    def m(self):
        return len(self.r)

    def nodal_kkt(self):
        """In variable order (x, u, lambda), the temporal KKT matrix of (4) couples all s stages densely.
        Both the Butcher matrix A and the terminal cost pullback fill every stage pair.
        """
        gauss, tau = self.gauss, self.horizon
        size = gauss.stages * self.n
        running = tau * block_diag(np.kron(np.diag(gauss.weights), self.q), np.kron(np.diag(gauss.weights), self.r))
        constraints = tau * np.hstack((np.kron(gauss.butcher, self.a), np.kron(gauss.butcher, self.b)))
        constraints[:, :size] -= np.eye(size)
        endpoint = np.hstack((np.kron(gauss.weights[None, :], self.a), np.kron(gauss.weights[None, :], self.b)))
        hessian = running + tau**2 * endpoint.T @ self.terminal @ endpoint
        return np.block([[hessian, constraints.T], [constraints, np.zeros((size, size))]])

    def modal_kkt(self):
        """Applying W to states and controls and B W to costates transforms (4) into the block-tridiagonal system of (14).
        Grouping variables by polynomial degree leaves running costs block-diagonal and confines the endpoint cost to k = 0.
        """
        w, inverse = self.gauss.w, self.gauss.w_inverse
        transform = block_diag(np.kron(w, np.eye(self.n)), np.kron(w, np.eye(self.m)),
                               np.kron(inverse.T, np.eye(self.n)))
        order = self.degree_order()
        return (transform.T @ self.nodal_kkt() @ transform)[np.ix_(order, order)]

    def degree_order(self):
        n, m, s = self.n, self.m, self.gauss.stages
        return np.concatenate([np.r_[k * n:(k + 1) * n, s * n + k * m:s * n + (k + 1) * m,
                                     s * (n + m) + k * n:s * (n + m) + (k + 1) * n] for k in range(s)])
