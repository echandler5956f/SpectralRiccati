import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import spectral_riccati as sre
from problems import LinearQuadratic, ScalarRegulator, pendulums


def test_rational_chart_repeats_the_errors_of_section_v(device):
    regulator, c = ScalarRegulator(), np.linspace(0, 1, 401)

    def errors(stages):
        solution = sre.solve(regulator.problem(), [1.0], regulator.horizon, stages, device=device)
        rational = solution.policy.gain(regulator.horizon * c)[:, 0, 0]
        nodal = solution.policy.gain(regulator.horizon * solution.nodes)[:, 0, 0]
        polynomial = solution.interpolation.evaluate(nodal, c)
        poles = np.polynomial.legendre.Legendre.fit(solution.nodes, solution.chart[0], stages - 1, [0, 1]).roots()
        return (np.abs(rational - regulator.gain(c)).max(), np.abs(polynomial - regulator.gain(c)).max(),
                np.abs(poles - regulator.conjugate_point).min())

    assert errors(12) == pytest.approx((5.5e-6, 1.1e-3, 3.4e-3), rel=0.05)
    rational, polynomial, _ = errors(24)
    assert rational < 1e-13
    assert polynomial == pytest.approx(1.9e-7, rel=0.05)


def test_gains_converge_as_theorem_4_states(device):
    lq = LinearQuadratic()
    times = np.linspace(0, lq.horizon, 41)
    exact = lq.gains(times)
    errors = []
    for stages in (32, 64, 128):
        solution = sre.solve(lq.problem(), [1, -1, 0.5], lq.horizon, stages, parameters=lq.parameters, device=device)
        assert solution.sqp_steps == 1
        errors.append(np.abs(solution.policy.gain(times) - exact).max())
    # At rho = 2 local modes in (46), Theorem 4 predicts O(s^{-4}) gain convergence, or a factor of 16 per doubling.
    assert errors[0] < 1e-5
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.2)
    assert errors[1] / errors[2] == pytest.approx(16, rel=0.2)


def test_policy_adds_the_gain_to_the_plan(device):
    lq = LinearQuadratic()
    policy = sre.solve(lq.problem(), [1, -1, 0.5], lq.horizon, 64, parameters=lq.parameters, device=device).policy
    shift = np.array([0.1, -0.05, 0.2])
    np.testing.assert_allclose(policy(0.7, policy.state(0.7) + shift), policy.control(0.7) + policy.gain(0.7) @ shift)


def test_controller_stabilizes_the_upright_pendulum(device):
    problem, period = pendulums(1), 0.05
    controller = sre.Controller(problem, horizon=2.0, stages=32, device=device)
    x = np.array([0.6, 0.0])
    for k in range(160):
        policy = controller.plan(k * period, x)
        x = solve_ivp(lambda t, y: problem.dynamics(y, policy(t, y)), (k * period, (k + 1) * period), x, rtol=1e-8,
                      atol=1e-10).y[:, -1]
    assert np.abs(x).max() < 1e-2


def test_quadrotor_example_tracks_to_nanometers(device):
    example = runpy.run_path(str(Path(__file__).parents[2] / "examples" / "quadrotor_tracking.py"))
    errors, _, krylov_steps = example["fly"](duration=0.3, device=device)
    assert errors.max() < 1e-8
    assert krylov_steps == 0


def test_barrier_keeps_controls_inside_their_bounds(device):
    lower, upper = -0.4, 0.4
    problem = sre.Problem(2, 1, lambda x, u, p: [x[1], u[0]],
                          lambda x, u, p: x @ x + 1e-3 * u @ u + sre.softplus_barrier(u, lower, upper, p[0]),
                          lambda x, p: 10 * x @ x, parameters=1)
    solution = None
    for sharpness in (5, 10, 20, 50, 100):
        solution = sre.solve(problem, [1.0, 0.0], 4.0, 128, guess=solution,
                             parameters=lambda t: np.full((1, t.size), sharpness), device=device)
    assert solution.converged
    assert solution.u.min() > 1.1 * lower and solution.u.max() < 1.1 * upper
    assert np.abs(solution.u).max() > 0.9 * upper


def test_barrier_matches_section_viii():
    u, lower, upper = np.array([0.2, 59.7]), np.array([-1, 0]), np.array([1, 60])
    v = (2 * u - upper - lower) / (upper - lower)
    expected = sum(np.log1p(np.exp(100 * (side * v - 1)))**2 for side in (1, -1)).sum()
    assert float(sre.softplus_barrier(u, lower, upper)) == pytest.approx(expected, rel=1e-12)
