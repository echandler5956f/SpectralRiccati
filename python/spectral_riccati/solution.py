"""Converged primal-dual polynomial trajectory, rational HJB feedback policy, and SQP iteration history."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import _core
from .interpolation import GaussInterpolation
from .policy import FeedbackPolicy


@dataclass(frozen=True)
class Solution:
    """Converged primal-dual trajectory, continuous-time HJB feedback policy, and SQP history.

    For a single problem, nodal arrays x, costate, rates, and costate_rates have shape (n, s) and u has shape (m, s),
    while batched solves prepend a leading batch axis and solution[b] slices out problem b. Quadrature nodes and weights
    lie on [0, 1], t gives physical node times on [0, horizon], and rates and costate_rates hold physical time
    derivatives. Evaluate policy in physical time t for closed-loop control u(t, x) or rational HJB gains, and use
    interpolation in normalized time c on [0, 1] to sample raw nodal arrays.

    When gains=True, chart stores X_i and the control-projected numerator -R_i^{-1} (B_i^T Y_i + S_i^T X_i) of shape
    (n * n + m * n, s) formed from (X_i, Y_i) in (35) and (49) to back policy. Per-step SQP metrics can be read through
    krylov_steps or column(name), with column names ("objective", "defect", "stationarity", "merit", "status",
    "krylov_steps", "krylov_converged", "step", "morse", "shift", "restoring").
    """

    nodes: np.ndarray
    weights: np.ndarray
    horizon: np.ndarray
    initial_state: np.ndarray
    x: np.ndarray
    u: np.ndarray
    costate: np.ndarray
    rates: np.ndarray
    costate_rates: np.ndarray
    terminal_costate: np.ndarray
    chart: np.ndarray
    objective: np.ndarray
    status: np.ndarray
    sqp_steps: np.ndarray
    history: np.ndarray
    solve_seconds: float

    @classmethod
    def read(cls, solver, solve_seconds):
        return cls(solver.nodes, solver.weights, solver["horizons"], solver["initial_states"], solver["states"],
                   solver["controls"], solver["costates"], solver["rates"], solver["costate_rates"],
                   solver["terminal_costates"], solver["chart"], solver["objectives"], solver["statuses"],
                   solver["iterations"], solver["history"], solve_seconds)

    def __len__(self):
        return len(self.objective)

    def __getitem__(self, b):
        return Solution(self.nodes, self.weights, *(getattr(self, name)[b] for name in (
            "horizon", "initial_state", "x", "u", "costate", "rates", "costate_rates", "terminal_costate", "chart",
            "objective", "status", "sqp_steps", "history")), self.solve_seconds)

    @property
    def t(self):
        return np.multiply.outer(self.horizon, self.nodes)

    @property
    def converged(self):
        return self.status == _core.STATUSES.index("converged")

    @property
    def status_name(self):
        return np.array(_core.STATUSES)[self.status]

    def column(self, name):
        """Extract one named SQP history column across accepted iterates for a single solve or each batch member."""
        if self.history.ndim == 3:
            return [member.column(name) for member in self]
        return self.history[..., :self.sqp_steps + 1, _core.HISTORY.index(name)]

    @property
    def krylov_steps(self):
        if self.history.ndim == 3:
            return [member.krylov_steps for member in self]
        return self.column("krylov_steps")[:-1].astype(int)

    @cached_property
    def interpolation(self):
        return GaussInterpolation(self.nodes, self.weights)

    @cached_property
    def policy(self):
        return FeedbackPolicy(self.interpolation, 0.0, self.horizon, self.initial_state, self.x, self.u, self.chart)
