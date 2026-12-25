import numpy as np
import pytest

import spectral_riccati as sre
from spectral_riccati import cpu
from problems import LinearQuadratic, pendulums


@pytest.mark.parametrize("chain_step", ["ResolventStep", "RiccatiKalmanStep"])
def test_threads_keep_every_digit(chain_step):
    solutions = [sre.solve(pendulums(3), [0.3] * 3 + [0.1] * 3, 5.0, 40, options={"chain_step": chain_step},
                           device="cpu", threads=threads) for threads in (1, 4)]
    np.testing.assert_array_equal(*(solution.u for solution in solutions))
    np.testing.assert_array_equal(*(solution.chart for solution in solutions))


def test_both_devices_reach_the_same_solution(gpu):
    lq = LinearQuadratic()
    on_gpu, on_cpu = (sre.solve(lq.problem(), [1, -1, 0.5], lq.horizon, 64, parameters=lq.parameters, device=device)
                      for device in (gpu, "cpu"))
    np.testing.assert_array_equal(on_cpu.krylov_steps, on_gpu.krylov_steps)
    np.testing.assert_allclose(on_cpu.u, on_gpu.u, atol=1e-10)
    np.testing.assert_allclose(on_cpu.policy.gain(1.3), on_gpu.policy.gain(1.3), rtol=1e-10)


def test_float_krylov_fields():
    reference = sre.solve(pendulums(1), [0.3, 0.1], 5.0, 48, device="cpu")
    solution = sre.solve(pendulums(1), [0.3, 0.1], 5.0, 48, device="cpu", krylov_tolerance=1e-5,
                         options={"lattice_real": "float", "krylov_real": "float"})
    assert solution.converged
    assert solution.objective == pytest.approx(reference.objective, rel=1e-6)


def test_host_arrays_share_the_solver_memory():
    solver = sre.Solver(pendulums(1), 32, batch=4, device="cpu")
    controls = solver.on_device("controls")
    controls[:] = 0.25
    assert (solver["controls"] == 0.25).all()


def test_errors_name_what_the_cpu_solver_needs(monkeypatch):
    with pytest.raises(ValueError, match="2048 stages"):
        sre.solve(pendulums(1), [0.3, 0.1], 5.0, 4096, device="cpu")
    with pytest.raises(ValueError, match="DoubleFloat"):
        sre.solve(pendulums(1), [0.3, 0.1], 5.0, 48, device="cpu", options={"lattice_real": "DoubleFloat"})
    with pytest.raises(ValueError, match="tolerance"):
        sre.solve(pendulums(1), [0.3, 0.1], 5.0, 48, device="cpu", krylov_tolerance=1e-17)
    monkeypatch.setenv("CXX", "no-such-compiler")
    cpu.compiler.cache_clear()
    with pytest.raises(RuntimeError, match="no-such-compiler"):
        cpu.compiler()
    cpu.compiler.cache_clear()
