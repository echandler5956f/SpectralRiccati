"""Symbolic statement of the Bolza optimal control problem (1) in NumPy or CasADi."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import casadi as ca

from .code_generation import model_source
from .derivatives import SymbolicProblem


@dataclass(frozen=True)
class Problem:
    """Minimize the integral of running_cost(x, u) plus terminal_cost(x(T)) subject to dx/dt = dynamics(x, u).

    Callbacks receive length-n state and length-m control arrays supporting NumPy and CasADi elementary operations. When
    parameters > 0, every callback receives a trailing parameter vector p sampled from p(t) at the Gauss nodes and at
    terminal time T, allowing reference trajectories, continuation weights, and explicit time to enter uniformly.

    By default, the LQ subproblem (2) uses the exact Lagrangian Hessian for Q, S, and R. Setting curvature to "cost"
    omits second derivatives of the dynamics in a Gauss-Newton approximation, while control_curvature_floor bounds the
    diagonal of R from below.
    """

    states: int
    controls: int
    dynamics: Callable
    running_cost: Callable
    terminal_cost: Callable
    parameters: int = 0
    curvature: str = "lagrangian"
    control_curvature_floor: float = 0.0

    def __post_init__(self):
        if self.curvature not in ("lagrangian", "cost"):
            raise ValueError(f"curvature is 'lagrangian' or 'cost', not {self.curvature!r}")

    @cached_property
    def symbolic(self):
        return SymbolicProblem(self)

    @cached_property
    def source(self):
        return model_source(self)

    @cached_property
    def dynamics_function(self):
        """Compiled CasADi evaluator mapping (x, u, p) columns to state-rate columns."""
        symbolic = self.symbolic
        return ca.Function("dynamics", [symbolic.x, symbolic.u, symbolic.p], [symbolic.dynamics])
