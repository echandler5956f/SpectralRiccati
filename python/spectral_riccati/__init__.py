"""Python interface to the Spectral Riccati Equations (SRE) on GPUs and CPUs.

This package implements The Spectral Riccati Equations of Optimal Control by Ethan Chandler and Guanrui Li, and equation
and algorithm numbers in docstrings refer to that paper. Define continuous-time dynamics and costs with Problem, solve
single or batched horizons with solve, or run 1 kHz receding-horizon control with Controller.
"""

from .barrier import softplus_barrier
from .controller import Controller
from .policy import FeedbackPolicy
from .problem import Problem
from .rollout import rollout
from .solution import Solution
from .solve import solve
from .solver import Solver

__all__ = ["Controller", "FeedbackPolicy", "Problem", "Solution", "Solver", "rollout", "softplus_barrier", "solve"]
