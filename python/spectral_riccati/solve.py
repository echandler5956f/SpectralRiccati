"""High-level entry point for single and batched Spectral Newton-Krylov SQP solves."""

import time

import numpy as np

from .solution import Solution
from .solver import Solver

DEFAULTS = {"krylov_tolerance": 1e-7, "krylov_max_iterations": 3000, "gains": True}


def solve(problem, initial_state, horizon, stages, guess=None, parameters=None, options=None, device="gpu", threads=1,
          **settings):
    """Solve a Bolza problem from initial_state of shape (n,), or a batch of problems from shape (batch, n).

    An optional guess supplies either a callable mapping node times to (rates, controls) columns or a previous Solution
    at any stage count, which resamples both primal trajectories and costates. Time-varying parameters are passed as a
    callable returning p(t) with one column per query time. Batched solves also accept per-member sequences for horizon,
    guess, and parameters. Pass device="cpu" and threads to execute on CPU worker threads instead of the GPU.

    The optional options dictionary passes compile-time lattice parameters to Solver (view_modes, view_depth,
    lattice_real, krylov_real, and fused_batches). Extra keyword arguments set runtime SqpSettings fields such as
    defect_tolerance and stationarity_tolerance (1e-6 by default), krylov_tolerance (1e-7), krylov_cycle_length
    (50), max_iterations (60), line_search (True), and gains (True).
    """
    initial_states = np.atleast_2d(np.asarray(initial_state, float))
    solver = Solver(problem, stages, len(initial_states), options, device, threads,
                    **{**DEFAULTS, **settings})
    start(solver, initial_states, horizon, guess, parameters)
    began = time.perf_counter()
    solver.run()
    solution = Solution.read(solver, time.perf_counter() - began)
    return solution if np.ndim(initial_state) == 2 else solution[0]


def start(solver, initial_states, horizon, guess=None, parameters=None, start_time=0.0):
    solver["initial_states"], solver["horizons"] = initial_states, horizon
    horizons = solver["horizons"]
    times = start_time + np.multiply.outer(horizons, solver.nodes)
    if isinstance(guess, Solution):
        warm_start(solver, guess)
    else:
        cold_start(solver, guess, times)
    if solver.problem.parameters:
        write_parameters(solver, parameters, times, start_time + horizons)


def cold_start(solver, guess, times):
    for name in ("rates", "controls", "costate_rates", "terminal_costates"):
        solver[name] = 0.0
    if guess is not None:
        rates, controls = zip(*(member(t) for member, t in zip(per_problem(guess, solver.batch), times)))
        solver["rates"], solver["controls"] = np.stack(rates), np.stack(controls)


def warm_start(solver, solution, nodes=None):
    """Resample a previous Solution's primal rates, controls, and costate rates onto normalized coordinates."""
    times = solver.nodes if nodes is None else nodes
    resampled = {"rates": solution.rates, "controls": solution.u, "costate_rates": solution.costate_rates}
    for name, values in resampled.items():
        solver[name] = solution.interpolation.evaluate(values, times)
    solver["terminal_costates"] = solution.terminal_costate


def write_parameters(solver, parameters, times, ends):
    if parameters is None:
        raise ValueError(f"problem declares {solver.problem.parameters} parameters, "
                         "so pass parameters as a callable p(t)")
    functions = per_problem(parameters, solver.batch)
    solver["stage_parameters"] = np.stack([np.asarray(p(t), float) for p, t in zip(functions, times)])
    solver["terminal_parameters"] = np.stack([np.asarray(p(np.array([end])), float)[:, 0]
                                              for p, end in zip(functions, ends)])


def per_problem(function, batch):
    return [function] * batch if callable(function) else function
