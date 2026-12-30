"""Runtime-compiled Spectral Newton-Krylov SQP solver (Algorithm 3) for GPUs and CPUs."""

from importlib import import_module

import numpy as np

from . import _core

MAX_STATES = 32
DEVICES = ("gpu", "cpu")


class Solver:
    """Manage the arrays and execution of a batch of problems sharing dynamics, costs, and stage count.

    First instantiation compiles the solver via NVRTC on the GPU or the system C++20 compiler on the CPU and caches the
    binary on disk. The Python runtime interface supports up to 32 states, while C++ NewtonSqp and CpuNewtonSqp accept
    arbitrary compile-time dimensions. On the CPU, worker threads parallelize across inter-node views of a single solve
    or across batch members on grids up to 2,048 stages.

    The options dictionary sets compile-time lattice parameters, defaulting to view_modes=2 (rho), view_depth=16 (s_j),
    lattice_real="double", krylov_real="double", and fused_batches=True. On the GPU, (lattice_real, krylov_real) can be
    ("double", "double"), ("DoubleFloat", "double"), ("float", "double"), or ("float", "float"), while the CPU backend
    accepts "double" or "float" for each. Extra keyword arguments set C++ SqpSettings fields, and passing
    krylov_max_iterations=0 runs the single-sweep Zero-Krylov SQP method of Corollary 1.

    Subscripting solver[name] reads or writes buffers by their C++ field names (listed with shapes and dtypes in
    solver.fields), with a leading batch axis and trailing stage axis. Calling on_device(name) returns a zero-copy NumPy
    view on the CPU or a DLPack tensor on the GPU for CuPy, JAX, or PyTorch. Each run integrates states and costates
    from rates, controls, costate_rates, and terminal_costates.
    """

    def __init__(self, problem, stages, batch=1, options=None, device="gpu", threads=1, **settings):
        if device not in DEVICES:
            raise ValueError(f"device must be one of {', '.join(DEVICES)}, got {device!r}")
        if problem.states > MAX_STATES:
            raise ValueError(f"Python runtime compilation supports up to {MAX_STATES} states, got {problem.states}")
        self.problem, self.stages, self.batch = problem, stages, batch
        solver_options = with_options(_core.SolverOptions(), options or {})
        if stages < 2 * solver_options.view_modes + 2:
            raise ValueError(f"view_modes={solver_options.view_modes} requires at least "
                             f"{2 * solver_options.view_modes + 2} stages, got {stages}")
        sizes = _core.ProblemSizes(problem.states, problem.controls, problem.parameters, stages, batch)
        sqp_settings = with_options(_core.SqpSettings(), {"integrate_costates": True, **settings})
        # Defer backend import so CPU-only runs never load CUDA shared libraries.
        backend = import_module(f".{device}", __package__)
        self._solver = backend.make_solver(problem, sizes, solver_options, sqp_settings, threads)
        self.fields = self._solver.fields()
        self.nodes, self.weights = self["nodes"], self["weights"]

    def __getitem__(self, name):
        return self._solver.read(name)

    def __setitem__(self, name, values):
        shape, scalar = self.fields[name]
        self._solver.write(name, np.ascontiguousarray(np.broadcast_to(np.asarray(values, scalar), shape)))

    def on_device(self, name):
        return self._solver.on_device(name)

    def run(self):
        self._solver.run()


def with_options(options, chosen):
    for name, value in chosen.items():
        if not hasattr(options, name):
            known = ", ".join(entry for entry in dir(options) if not entry.startswith("_"))
            raise TypeError(f"{type(options).__name__} has no option {name} (valid options are {known})")
        setattr(options, name, value)
    return options
