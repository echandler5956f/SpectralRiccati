import casadi as ca
import numpy as np
import pytest

import spectral_riccati as sre
from problems import pendulums


def elementary(x, u):
    a, b = x
    return [ca.tanh(a) + ca.atan2(b, 2 + a) + ca.log(3 + a) + ca.if_else(a > b, a, b) + u[0],
            ca.sinh(b / 4) + ca.fmin(a, b) + (4 + a)**1.5 + ca.fabs(b) + ca.asin(a / 9) + ca.expm1(b / 5) + u[0]**3]


def test_elementary_functions_match_casadi(device):
    problem = sre.Problem(2, 1, elementary, lambda x, u: ca.cosh(x[0] / 5) + u @ u, lambda x: ca.acos(x[1] / 9))
    solver = sre.Solver(problem, 8, max_iterations=0, gains=False, device=device)
    solver["horizons"], solver["initial_states"], solver["rates"] = 1.0, [0.3, -0.2], 0.1
    solver["controls"] = np.linspace(-1, 1, 8)
    solver.run()
    x, u = solver["states"][0], solver["controls"][0]
    jacobian = ca.Function("a", [problem.symbolic.x, problem.symbolic.u],
                           [ca.jacobian(problem.symbolic.dynamics, problem.symbolic.x)])
    for i in range(8):
        expected = np.array(jacobian(x[:, i], u[:, i]))
        np.testing.assert_allclose(solver["state_jacobians"][0, :, i].reshape(2, 2), expected, rtol=1e-13)


def test_mistakes_are_named(device):
    with pytest.raises(ValueError, match="1 rates for 2 states"):
        sre.solve(sre.Problem(2, 1, lambda x, u: x[:1], lambda x, u: u @ u, lambda x: 0), [0, 0], 1.0, 8, device=device)
    with pytest.raises(TypeError, match="no option tolerence"):
        sre.solve(pendulums(1), [0, 0], 1.0, 8, tolerence=1e-3, device=device)
    with pytest.raises(ValueError, match="at least 6 stages"):
        sre.solve(pendulums(1), [0, 0], 1.0, 4, device=device)


@pytest.mark.parametrize("lattice_real, view_modes, states", [("float", 2, 160), ("double", 2, 160), ("float", 3, 128),
                                                              ("double", 3, 80)])
def test_gpu_names_its_largest_state(gpu, lattice_real, view_modes, states):
    count = states // 2 + 1
    with pytest.raises(ValueError, match=f"up to {states} states"):
        sre.solve(pendulums(count), np.zeros(2 * count), 1.0, 8, device=gpu,
                  options={"lattice_real": lattice_real, "view_modes": view_modes})


def test_numpy_code_states_a_problem(device):
    def dynamics(x, u):
        c, s = np.cos(x[0]), np.sin(x[0])
        rotation = np.array([[c, -s], [s, c]])
        velocity = rotation @ np.array([u[0], np.tanh(x[1])]) / np.sqrt(1 + x[1:] @ x[1:])
        return np.concatenate([[np.arctan2(x[1], 2.0) + abs(u[0])], velocity])

    problem = sre.Problem(3, 1, dynamics, lambda x, u: np.sum(x**2) + u @ u, lambda x: np.linalg.norm(x + 3))
    x, u = np.array([0.4, -0.7, 0.2]), np.array([0.3])
    np.testing.assert_allclose(np.array(problem.dynamics_function(x, u, [])).ravel(), dynamics(x, u), rtol=1e-14)
    assert sre.solve(problem, x, 0.5, 16, device=device).status_name in ("converged", "capped")


def test_branches_point_to_if_else():
    with pytest.raises(TypeError, match="casadi.if_else"):
        sre.solve(sre.Problem(1, 1, lambda x, u: x if x[0] > 0 else u, lambda x, u: u @ u, lambda x: 0), [1.0], 1.0, 8,
                  device="cpu")
