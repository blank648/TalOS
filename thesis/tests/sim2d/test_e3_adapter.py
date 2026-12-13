from collections import Counter
from inspect import signature
from typing import get_args

import numpy as np
import pytest
from numpy.typing import NDArray

from ml.dataset.generate import _encode_episode, _neighbor_frames
from sim2d import e3_adapter, sim
from sim2d.scenario import AgentScenario, Scenario
from sim2d.vehicle import VehicleState
from sim2d.world import World


def _record_inputs(scenario, wrap_policy=None):
    inputs = []

    def predict(ego, scan, neighbors):
        inputs.append((ego, scan, neighbors))
        return 0.25, 0.0

    result = e3_adapter._run_e3_episode(scenario, predict, wrap_policy=wrap_policy)
    dt = World(scenario.quadrant).vehicle.dt
    delays = {spec.agent_id: spec.start_delay for spec in scenario.agents}
    keys = [(frame.tick, step.agent_id) for frame in result.ticks for step in frame.agents
            if frame.tick * dt >= delays[step.agent_id]]
    return result, dict(zip(keys, inputs, strict=True))


def test_private_optional_adapter_matches_data1_and_preserves_public_api(monkeypatch):
    assert get_args(sim.PolicyFn) == ([VehicleState, NDArray[np.float64], sim.PolicyContext], tuple[float, float])
    assert tuple(signature(sim.PolicyContext).parameters) == (
        "tick", "agent_id", "route", "world", "lease", "arbiter", "leader",
    )
    assert tuple(signature(sim.run_episode).parameters) == ("scenario", "policy_fn")
    scenario = Scenario(42, (AgentScenario(0, "N", "S", 0.1),
                             AgentScenario(1, "N", "S", 0.7, 0.031)), 0.0, "NE")
    with monkeypatch.context() as patch:
        def unexpected(*_args, **_kwargs):
            pytest.fail("ordinary SIM-1 must not capture E3 geometry")

        patch.setattr(e3_adapter, "_neighbor_frames", unexpected)
        regular = sim.run_episode(scenario, lambda *_: (0.25, 0.0))
    episode, inputs = _record_inputs(scenario)
    assert regular.trajectory_sha256() == episode.trajectory_sha256()
    assert episode.outcomes == regular.outcomes

    _, arrays = _encode_episode(episode, "train")
    assert len(inputs) > len(arrays["tick"]) > 0
    for row, key in enumerate(zip(arrays["tick"], arrays["agent_id"], strict=True)):
        if key not in inputs:
            assert key[1] == 1 and key[0] < 2
            continue
        ego, scan, neighbors = inputs[key]
        assert ego.dtype == np.float32 and scan.dtype == np.uint16 and neighbors.dtype == np.float32
        np.testing.assert_array_equal(ego, arrays["obs56"][row, :8])
        np.testing.assert_array_equal(scan, arrays["scan360"][row])
        np.testing.assert_array_equal(neighbors, arrays["nbrs_all"][row])


def test_scan_zoh_per_tick_ego_and_collision_exit_membership():
    scenario = Scenario(42, (AgentScenario(0, "N", "S", 0.1),
                             AgentScenario(1, "N", "S", 0.7),
                             AgentScenario(2, "E", "S", 0.1)), 0.0, "NE")

    def wrap(policy):
        def command(state, obs, context):
            action = policy(state, obs, context)
            return {0: (1.0, 1.0), 1: (0.0, 0.0)}.get(context.agent_id, action)

        return command

    episode, inputs = _record_inputs(scenario, wrap)
    assert episode.outcomes == {0: sim.Status.COLLIDED, 1: sim.Status.DEADLOCK, 2: sim.Status.SUCCESS}
    world = World(scenario.quadrant)
    ranks = {spec.agent_id: world.rank(spec.entry) for spec in scenario.agents}
    collided = {}
    seen_after_exit = False
    for frame in episode.ticks:
        agent_steps = {step.agent_id: step for step in frame.agents}
        if 1 in agent_steps:
            step = agent_steps[1]
            ego, scan, neighbors = inputs[frame.tick, 1]
            np.testing.assert_array_equal(ego, step.obs56[:8].astype(np.float32))
            if frame.tick == step.scan_tick:
                traffic = collided | {i: other.state for i, other in agent_steps.items()}
                np.testing.assert_array_equal(neighbors, _neighbor_frames(traffic, [1], ranks, world)[1])
                np.testing.assert_array_equal(scan, np.rint(step.scan360 * 1000).astype(np.uint16))
                if 2 not in agent_steps:
                    seen_after_exit = True
                    assert 0 in collided
                    assert np.count_nonzero(neighbors[:, 4]) == 1 and neighbors[0, 4] == ranks[0]
            else:
                scan_ego, held_scan, held_neighbors = inputs[step.scan_tick, 1]
                assert scan is held_scan and neighbors is held_neighbors
                assert not np.array_equal(ego[:3], scan_ego[:3])
                np.testing.assert_array_equal(ego[5:8], scan_ego[5:8])
        for i, step in agent_steps.items():
            if step.status == sim.Status.COLLIDED:
                collided[i] = step.next_state
    assert seen_after_exit


def test_no_extra_rng_and_no_access_to_lease_arbiter_future_or_labels(monkeypatch):
    scenario = Scenario(42, (AgentScenario(0, "S", "S", 0.1),), 0.12, "NE")
    draws = Counter()
    default_rng = sim.default_rng

    def count_rng(seed):
        source = default_rng(seed)
        draws["generator", seed.spawn_key] += 1

        class CountedRNG:
            def __getattr__(self, name):
                sample = getattr(source, name)

                def draw(*args, **kwargs):
                    draws[name, seed.spawn_key] += 1
                    return sample(*args, **kwargs)

                return draw

        return CountedRNG()

    class AgentIdOnly:
        __slots__ = ("agent_id",)

        def __init__(self, _tick, agent_id, *_):
            self.agent_id = agent_id

    monkeypatch.setattr(sim, "default_rng", count_rng)
    monkeypatch.setattr(sim, "PolicyContext", AgentIdOnly)
    regular = sim.run_episode(scenario, lambda *_: (0.25, 0.0))
    regular_draws = draws.copy()
    draws.clear()
    observed = []

    def predict(ego, scan, neighbors, /):
        assert all(type(value) is np.ndarray for value in (ego, scan, neighbors))
        assert ego.shape == (8,) and ego.base is None
        assert scan.shape == (360,) and not scan.flags.writeable
        assert neighbors.shape == (9, 6) and not neighbors.flags.writeable
        observed.append(ego)
        return 0.25, 0.0

    adapted = e3_adapter._run_e3_episode(scenario, predict)
    assert draws == regular_draws
    assert draws["normal", (0,)] > 0 and draws["normal", (1,)] > 0 and draws["standard_normal", (1,)] == 1
    assert adapted.trajectory_sha256() == regular.trajectory_sha256()
    assert adapted.outcomes == regular.outcomes and adapted.admission_failure == regular.admission_failure
    for base, episode, ego in zip(regular.ticks, adapted.ticks, observed, strict=True):
        (before,), (after,) = base.agents, episode.agents
        np.testing.assert_array_equal(before.scan360, after.scan360)
        np.testing.assert_array_equal(before.obs56, after.obs56)
        np.testing.assert_array_equal(ego, before.obs56[:8].astype(np.float32))
