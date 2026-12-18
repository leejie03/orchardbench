"""Exercise graph parity on a tree, robot and fruit with collisions enabled."""

import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.parametrize("breaking", [False, True])
def test_orchard_graph_matches_uncaptured_short_rollout(breaking):
    import warp as wp
    from treesim.builder import generate_and_build
    from treesim.config import TreeConfig
    from treesim.sim import Sim

    wp.set_device("cuda:0")
    config = TreeConfig.compliant("apple")
    config.seed = 0
    config.device = "cuda:0"
    config.fruit.enabled = True
    config.fruit.max_count = 10
    config.robot.enabled = True
    config.foliage.set_density(0.3)
    config.breaking.enabled = breaking
    tree = generate_and_build(config, max_bodies=60000)

    def run(captured):
        sim = Sim(tree, fps=60, substeps=3, enable_breaking=breaking, collisions=True)
        assert sim.apples is not None, "test requires fruit"
        if captured:
            sim._capture()
            assert sim._graph is not None, "GPU graph capture failed"
        snapshots = []
        for frame in range(11):
            if frame:
                sim.step()
            if frame in (0, 1, 3, 10):
                snapshots.append((
                    sim.state_0.body_q.numpy().copy(),
                    sim.state_0.body_qd.numpy().copy(),
                    sim.state_0.joint_q.numpy().copy(),
                    sim.state_0.joint_qd.numpy().copy(),
                    sim.apples.detached.copy(),
                    np.asarray([sim.breaker.broken_count if sim.breaker else 0]),
                ))
        if breaking:
            assert sim.breaker is not None
            assert sim.breaker.broken_count == 0, "shared-model comparison requires no breaks"
        return snapshots

    plain = run(False)
    captured = run(True)
    for frame, baseline, graph in zip((0, 1, 3, 10), plain, captured, strict=True):
        for name, left, right in zip(
            ("body_q", "body_qd", "joint_q", "joint_qd", "fruit_detached", "branch_breaks"),
            baseline, graph, strict=True,
        ):
            assert left.shape == right.shape
            if name in ("fruit_detached", "branch_breaks"):
                np.testing.assert_array_equal(left, right)
            else:
                assert np.isfinite(left).all() and np.isfinite(right).all()
                delta = float(np.max(np.abs(left - right), initial=0))
                print(f"ORCHARD_GRAPH breaking={breaking} frame={frame} field={name} max_diff={delta:.9g}", flush=True)
                np.testing.assert_allclose(right, left, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_orchard_graph_survives_a_forced_branch_break():
    import warp as wp
    from treesim.builder import generate_and_build
    from treesim.config import TreeConfig
    from treesim.sim import Sim

    wp.set_device("cuda:0")

    def run(captured):
        config = TreeConfig.compliant("apple")
        config.seed = 0
        config.device = "cuda:0"
        config.breaking.enabled = True
        config.fruit.enabled = True
        config.fruit.max_count = 10
        config.robot.enabled = True
        config.foliage.set_density(0.3)
        tree = generate_and_build(config, max_bodies=60000)
        sim = Sim(tree, fps=60, substeps=3, enable_breaking=True, collisions=True)
        assert sim.breaker is not None and sim.breaker.n > 0
        # Force a specific rupture in this test only; production limits remain unchanged.
        sim.breaker.m_max[0] = -1.0
        sim.breaker._hyst = 1
        if captured:
            sim._capture()
            assert sim._graph is not None, "GPU graph capture failed"
        for _ in range(10):
            sim.step()
        assert sim.breaker.broken[0]
        state = sim.state_0.body_q.numpy().copy()
        assert np.isfinite(state).all()
        return state, sim.breaker.broken.copy()

    plain, plain_broken = run(False)
    captured, captured_broken = run(True)
    np.testing.assert_array_equal(captured_broken, plain_broken)
    print(f"FORCED_BREAK_GRAPH max_diff={np.max(np.abs(captured-plain)):.9g}", flush=True)
    np.testing.assert_allclose(captured, plain, rtol=1e-4, atol=1e-4)
