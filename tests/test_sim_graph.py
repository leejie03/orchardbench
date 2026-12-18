"""Verify OrchardBench's captured substep loop advances the same state as CPU-driven launches."""

from types import SimpleNamespace

import numpy as np
import pytest


def test_capture_failure_restores_state_references(monkeypatch):
    from treesim import sim as sim_module

    sim = sim_module.Sim.__new__(sim_module.Sim)
    first, second = object(), object()
    sim.state_0, sim.state_1 = first, second
    sim._graph = object()
    sim.model = SimpleNamespace(device="cuda")
    monkeypatch.setattr(sim_module.wp, "get_device", lambda device: SimpleNamespace(is_cuda=True))

    class Capture:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fail(*, graph_capture):
        assert graph_capture
        sim.state_0, sim.state_1 = sim.state_1, sim.state_0
        raise RuntimeError("capture failed")

    sim._simulate = fail
    monkeypatch.setattr(sim_module.wp, "ScopedCapture", Capture)
    sim._capture()
    assert sim._graph is None
    assert sim.state_0 is first and sim.state_1 is second


@pytest.mark.gpu
@pytest.mark.parametrize("substeps", [1, 2, 3, 4])
@pytest.mark.parametrize("contact", [False, True])
def test_captured_sim_matches_uncaptured_physics(substeps, contact):
    import newton
    import warp as wp
    from treesim.config import TreeConfig
    from treesim.sim import Sim

    def run(captured):
        builder = newton.ModelBuilder()
        if contact:
            builder.add_ground_plane()
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0, 0, 0.3 if contact else 3), wp.quat_identity())
        )
        builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize()
        config = TreeConfig()
        config.physics.linear_drag = 0.0
        config.physics.angular_drag = 0.0
        config.physics.ground_z = -100.0
        tree = SimpleNamespace(
            model=model,
            config=config,
            apple_data=None,
            robot_data=None,
            state_pair=lambda: (model.state(), model.state()),
        )
        sim = Sim(tree, fps=60, substeps=substeps, enable_breaking=False, collisions=contact)
        if captured:
            sim._capture()
            assert sim._graph is not None, "GPU graph capture failed"
        positions, velocities = [], []
        for _ in range(60 if contact else 30):
            sim.step()
            positions.append(float(sim.state_0.body_q.numpy()[body, 2]))
            velocities.append(sim.state_0.body_qd.numpy()[body].copy())
        return np.asarray(positions), np.asarray(velocities)

    uncaptured_q, uncaptured_v = run(False)
    captured_q, captured_v = run(True)
    if contact:
        assert 0.05 < uncaptured_q[-1] < 0.15, "box did not settle on the ground"
    print(
        f"SIM_GRAPH substeps={substeps} contact={contact} "
        f"position_max_diff={np.max(np.abs(uncaptured_q-captured_q)):.9f} "
        f"velocity_max_diff={np.max(np.abs(uncaptured_v-captured_v)):.9f}"
    )
    np.testing.assert_allclose(captured_q, uncaptured_q, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(captured_v, uncaptured_v, rtol=1e-4, atol=1e-4)
