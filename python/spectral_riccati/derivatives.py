"""Symbolic CasADi differentiation of the Bolza problem (1) into the LQ subproblem blocks of (2)."""

import casadi as ca
import numpy as np

from .scalar import Scalar, expression_of


def column(entries):
    if isinstance(entries, ca.SX):
        return entries
    return ca.vertcat(*(expression_of(entry) for entry in np.atleast_1d(np.asarray(entries, dtype=object)).ravel()))


def scalars(name, count):
    return np.array([Scalar(ca.SX.sym(f"{name}_{e}")) for e in range(count)], dtype=object)


class SymbolicProblem:
    """Differentiate dynamics and costs to form stage Jacobians, gradients, and exact or Gauss-Newton Hessians."""

    def __init__(self, problem):
        x, u, p = (scalars(name, count) for name, count in
                   (("x", problem.states), ("u", problem.controls), ("p", problem.parameters)))
        with_parameters = (p,) if problem.parameters else ()
        self.x, self.u, self.p = column(x), column(u), column(p)
        self.costate = ca.SX.sym("nu", problem.states)
        self.dynamics = column(problem.dynamics(x, u, *with_parameters))
        self.running_cost = column(problem.running_cost(x, u, *with_parameters))
        self.terminal_cost = column(problem.terminal_cost(x, *with_parameters))
        if self.dynamics.numel() != problem.states:
            raise ValueError(f"dynamics returns {self.dynamics.numel()} rates for {problem.states} states")
        for name in ("running_cost", "terminal_cost"):
            if getattr(self, name).numel() != 1:
                raise ValueError(f"{name} returns {getattr(self, name).numel()} values instead of one")
        self.curvature_function = self.running_cost
        if problem.curvature == "lagrangian":
            self.curvature_function += ca.dot(self.costate, self.dynamics)
        self.control_curvature_floor = problem.control_curvature_floor

    def stage_model(self):
        n = self.x.numel()
        hessian = ca.hessian(self.curvature_function, ca.vertcat(self.x, self.u))[0]
        return {
            "stage.dynamics": self.dynamics,
            "stage.state_jacobian": ca.jacobian(self.dynamics, self.x),
            "stage.control_jacobian": ca.jacobian(self.dynamics, self.u),
            "stage.state_hessian": hessian[:n, :n],
            "stage.control_hessian": self.with_curvature_floor(hessian[n:, n:]),
            "stage.cross_hessian": hessian[:n, n:],
            "stage.state_gradient": ca.gradient(self.running_cost, self.x),
            "stage.control_gradient": ca.gradient(self.running_cost, self.u),
        }

    def with_curvature_floor(self, control_hessian):
        # Flooring diagonal entries of R bounds eliminated authority B R^{-1} B^T on nonconvex early iterates.
        floored = ca.densify(control_hessian)
        for k in range(floored.shape[0]):
            floored[k, k] = ca.fmax(floored[k, k], self.control_curvature_floor)
        return floored

    def terminal_model(self):
        hessian, gradient = ca.hessian(self.terminal_cost, self.x)
        return {"terminal.gradient": gradient, "terminal.hessian": hessian}
