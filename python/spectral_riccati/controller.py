"""Receding-horizon real-time iteration controller of Section VIII-B."""

import numpy as np

from .policy import FeedbackPolicy
from .solution import Solution
from .solve import default_settings, start, warm_start, write_parameters
from .solver import Solver

REAL_TIME = {"min_iterations": 1, "max_iterations": 1, "evaluate_last_iterate": False, "line_search": False,
             "krylov_tolerance": 4e-4, "krylov_max_iterations": 64, "krylov_cycle_length": 64, "gains": True}


class Controller:
    """Replan a receding horizon with one full SQP step per tick from the time-shifted previous trajectory.

    The initial call to plan solves to KKT convergence, and subsequent calls run a single step using an FP32 lattice
    preconditioner inside FP64 outer arithmetic at the 4e-4 GMRES tolerance of Section VIII-B. Each call returns a
    FeedbackPolicy whose rational HJB gain chart (49) closes the loop continuously between replans.
    """

    def __init__(self, problem, horizon, stages, guess=None, options=None, device="gpu", threads=1, **settings):
        self.problem, self.horizon, self.guess = problem, float(horizon), guess
        options = {"lattice_real": "float", **(options or {})}
        self.first = Solver(problem, stages, 1, options, device, threads, **default_settings(stages))
        self.solver = Solver(problem, stages, 1, options, device, threads, **{**REAL_TIME, **settings})
        self.reset()

    def reset(self):
        self.last = self.planned_at = None

    def plan(self, t, x, parameters=None):
        """Advance the horizon to start time t and measured state x, sampling parameters(t) in physical time."""
        if self.last is None:
            solver = self.first
            start(solver, np.asarray(x, float)[None], self.horizon, self.guess, parameters, start_time=t)
        else:
            solver = self.solver
            self.shift(t, x, parameters)
        solver.run()
        self.last, self.planned_at = Solution.read(solver, None)[0], t
        return FeedbackPolicy(self.last.interpolation, t, self.horizon, self.last.initial_state, self.last.x,
                              self.last.u, self.last.chart)

    def shift(self, t, x, parameters):
        # Clamping shifted normalized coordinates at 1 holds nodes advancing past the prior horizon at terminal values.
        solver = self.solver
        solver["initial_states"], solver["horizons"] = x, self.horizon
        warm_start(solver, self.last, np.minimum(solver.nodes + (t - self.planned_at) / self.horizon, 1.0))
        if self.problem.parameters:
            write_parameters(solver, parameters, t + self.horizon * solver.nodes[None], np.array([t + self.horizon]))

    @property
    def krylov_steps(self):
        return int(self.last.column("krylov_steps")[0])
