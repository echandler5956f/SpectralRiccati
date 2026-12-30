import tracemalloc

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import spectral_riccati as sre
from spectral_riccati.interpolation import GaussInterpolation
from problems import ORBIT_HORIZON, orbit_transfer, pendulums

# Archived Section VIII-A iteration counts and objectives from paper/data/orbit/sre.
ORBIT_RECORDS = {2**12: ([4, 18, 12, 16, 14, 15], 2.542754878709e-04), 2**14: ([1, 2, 2, 2, 2, 2], 2.535084847641e-04),
                 2**16: ([0, 1, 1, 1, 1, 1], 2.535084847638e-04)}


@pytest.mark.parametrize("stages", ORBIT_RECORDS)
def test_orbit_transfer_repeats_the_recorded_steps(stages, gpu):
    problem = orbit_transfer()
    coast = sre.rollout(problem, [1, 0, 1, 0], ORBIT_HORIZON, tolerance=1e-13)
    solution = sre.solve(problem, [1, 0, 1, 0], ORBIT_HORIZON, stages, guess=coast, gains=False, device=gpu)
    krylov_steps, objective = ORBIT_RECORDS[stages]
    assert solution.converged
    assert solution.krylov_steps.tolist() == krylov_steps
    assert solution.objective == pytest.approx(objective, rel=1e-10)


@pytest.mark.parametrize("count", [1, 3, 10])
def test_uncoupled_pendulums_add_up(count, device):
    one = sre.solve(pendulums(1), [0.3, 0.1], 5.0, 64, device=device)
    many = sre.solve(pendulums(count), [0.3] * count + [0.1] * count, 5.0, 64, device=device)
    assert many.converged
    assert many.objective == pytest.approx(count * one.objective, rel=1e-9)


def test_block_teams_solve_large_states(device):
    one = sre.solve(pendulums(1), [0.3, 0.1], 5.0, 64, device=device)
    many = sre.solve(pendulums(18), [0.3] * 18 + [0.1] * 18, 5.0, 64, options={"lattice_real": "float"}, device=device)
    assert many.converged
    assert many.objective == pytest.approx(18 * one.objective, rel=1e-9)
    assert many.policy.gain(0.0) == pytest.approx(np.kron(one.policy.gain(0.0), np.eye(18)), abs=1e-4)


def test_one_state(device):
    scalar = sre.Problem(1, 1, lambda x, u: x + u, lambda x, u: (x @ x + u @ u) / 2, lambda x: 0)
    solution = sre.solve(scalar, [1.0], 3.0, 24, device=device)
    alpha = 3 * np.sqrt(2)
    value = np.sinh(alpha) / (np.sqrt(2) * np.cosh(alpha) - np.sinh(alpha))
    assert solution.objective == pytest.approx(value / 2, rel=1e-6)
    assert solution.policy.gain(0.0)[0, 0] == pytest.approx(-value, rel=1e-5)


def test_polynomial_solution_follows_the_dynamics(device):
    problem = pendulums(1)
    solution = sre.solve(problem, [np.pi - 0.2, 0], 3.0, 96, defect_tolerance=1e-10, stationarity_tolerance=1e-10,
                         krylov_tolerance=1e-10, device=device)
    flight = solve_ivp(lambda t, x: problem.dynamics(x, solution.policy.control(t)), (0, 3), solution.initial_state,
                       method="DOP853", rtol=1e-11, atol=1e-11, t_eval=np.linspace(0, 3, 13))
    assert np.abs(solution.policy.state(flight.t) - flight.y).max() < 1e-7


def test_refinement_starts_from_a_coarse_solution(device):
    problem = pendulums(1)
    coarse = sre.solve(problem, [2.5, 0.0], 5.0, 48, device=device)
    cold, refined = (sre.solve(problem, [2.5, 0.0], 5.0, 96, guess=guess, device=device) for guess in (None, coarse))
    assert refined.sqp_steps < cold.sqp_steps
    assert refined.objective == pytest.approx(cold.objective, rel=1e-9)


@pytest.mark.parametrize("options", [{"lattice_real": "float"}, {"lattice_real": "DoubleFloat"},
                                     {"view_depth": 4}, {"view_modes": 3}])
def test_every_lattice_solves_the_same_problem(options, device):
    if device == "cpu" and options.get("lattice_real") == "DoubleFloat":
        pytest.skip("double-float arithmetic makes up for slow doubles, which only GPUs have")
    reference = sre.solve(pendulums(1), [0.3, 0.1], 5.0, 48, device=device)
    solution = sre.solve(pendulums(1), [0.3, 0.1], 5.0, 48, options=options, device=device)
    assert solution.converged
    assert solution.objective == pytest.approx(reference.objective, rel=1e-9)


def test_evaluation_on_long_horizons_stays_in_bounded_memory():
    stages, times = 1 << 17, 2000
    nodes = (1 - np.cos(np.pi * (np.arange(stages) + 0.75) / (stages + 0.5))) / 2
    interpolation = GaussInterpolation(nodes, np.full(stages, 1 / stages))
    tracemalloc.start()
    c = np.linspace(0.1, 0.9, times)
    values = interpolation.evaluate(np.ones((2, stages)), c)
    peak_bytes = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    np.testing.assert_allclose(values, 1, rtol=1e-9)
    assert peak_bytes < 0.25 * times * stages * 8
