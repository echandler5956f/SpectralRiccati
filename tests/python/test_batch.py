import numpy as np
import pytest

import spectral_riccati as sre
from problems import LinearQuadratic, pendulums

INITIAL_STATES = np.array([[0.3, 0.1], [2.5, 0.0], [-1.0, 0.4], [0.0, 0.0], [3.0, -0.2]])
HORIZONS = np.array([5.0, 4.0, 3.0, 5.0, 4.5])


@pytest.mark.parametrize("fused", [True, False])
def test_members_match_single_solves(fused, device):
    options = {"lattice_real": "float", "view_depth": 2, "fused_batches": fused}
    batch = sre.solve(pendulums(1), INITIAL_STATES, HORIZONS, 48, options=options, device=device, threads=2)
    for b, (initial_state, horizon) in enumerate(zip(INITIAL_STATES, HORIZONS)):
        single = sre.solve(pendulums(1), initial_state, horizon, 48, options=options, device=device)
        assert batch[b].status_name == single.status_name
        assert batch[b].sqp_steps == single.sqp_steps
        assert batch[b].objective == pytest.approx(single.objective, rel=1e-9, abs=1e-12)
        np.testing.assert_allclose(batch[b].u, single.u, atol=1e-6)


def test_members_have_their_own_parameters(device):
    lq = LinearQuadratic()
    phases = (0.0, 0.7)
    shifted = [lambda t, phase=phase: np.sin(t + phase)[None] for phase in phases]
    batch = sre.solve(lq.problem(), np.ones((2, 3)), lq.horizon, 32, parameters=shifted,
                      options={"fused_batches": False}, device=device)
    for b, parameters in enumerate(shifted):
        single = sre.solve(lq.problem(), np.ones(3), lq.horizon, 32, parameters=parameters, device=device)
        np.testing.assert_allclose(batch[b].policy.gain(1.3), single.policy.gain(1.3), rtol=1e-9)


def test_device_arrays_share_the_solver_memory(gpu):
    cupy = pytest.importorskip("cupy")
    solver = sre.Solver(pendulums(1), 32, batch=4, krylov_tolerance=1e-7, options={"fused_batches": False}, device=gpu)
    solver["horizons"], solver["initial_states"] = 5.0, INITIAL_STATES[:4]
    controls = cupy.from_dlpack(solver.on_device("controls"))
    controls[:] = 0.25
    assert (solver["controls"] == 0.25).all()
    solver.run()
    best = cupy.from_dlpack(solver.on_device("objectives")).argmin()
    assert int(best) == solver["objectives"].argmin()


def test_batch_history_lists_every_member(device):
    batch = sre.solve(pendulums(1), INITIAL_STATES, HORIZONS, 48, options={"fused_batches": False}, device=device)
    assert [steps.size for steps in batch.krylov_steps] == batch.sqp_steps.tolist()
    assert all(objective[-1] == final for objective, final in zip(batch.column("objective"), batch.objective))
