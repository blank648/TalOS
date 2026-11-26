"""OBS-1 contract checks on the scene also replayed by the native CTest."""

import itertools
import json
from math import cos, pi, sin
from pathlib import Path
import subprocess

import numpy as np
import pytest

import talos_py as core


THESIS = Path(__file__).resolve().parents[2]


def agent(row):
    agent_id, x, y, theta, speed = row
    return core.Agent(agent_id, (x, y, theta), speed)


@pytest.fixture
def scene():
    return json.loads((THESIS / "tests/fixtures/scene_4nbrs.json").read_text())


def scans(scene, ego, others, map_spec):
    dx, dy, yaw = scene["laser_extrinsics"]
    pose = ego.base
    c, s = cos(pose.theta), sin(pose.theta)
    laser = (pose.x + c * dx - s * dy, pose.y + s * dx + c * dy, pose.theta + yaw)
    phys = core.raycast(laser, scene["segments"], [])
    virt = core.raycast(laser, [], [other.footprint(map_spec) for other in others])
    return phys, virt


def replay(scene):
    ego = agent(scene["ego"])
    others = list(map(agent, scene["others"]))
    spec = core.MapSpec(*scene["map_spec"])
    phys, virt = scans(scene, ego, others, spec)
    return core.build_obs56(ego, others, spec, scene["goal"], scene["proprioception"], phys, virt)


def ids(ego, others, spec):
    return [a.agent_id for a in core.select_neighbors(ego, others, spec)]


def test_fixture_slots_goal_and_lidar(scene):
    result = replay(scene)
    obs = result.values
    assert result.obs_version == "obs56-v1"
    assert obs.shape == (56,)
    np.testing.assert_array_equal(obs[:5], scene["proprioception"])
    # Ego faces north. Ego-forward is +world_y, ego-left is -world_x.
    np.testing.assert_allclose(obs[5:8], [3.4, 0.85, pi], atol=1e-14, rtol=0)
    expected_slots = [
        [-0.10, 0.71, -0.32, -0.10],  # 12
        [0.10, 1.01, -0.32, -0.30],   # 7
        [1.61, 1.35, -0.49, 0.0],     # 31, behind north wall
    ]
    np.testing.assert_allclose(obs[44:].reshape(3, 4), expected_slots, atol=1e-14, rtol=0)

    spec = core.MapSpec(*scene["map_spec"])
    ego = agent(scene["ego"])
    others = list(map(agent, scene["others"]))
    assert ids(ego, others, spec) == scene["selected_ids"]
    assert 3 not in ids(ego, [a for a in others if a.agent_id == 3], spec)
    phys, virt = scans(scene, ego, others, spec)
    expected = np.roll(np.minimum(phys, virt), 5).reshape(36, 10).min(axis=1)
    np.testing.assert_array_equal(obs[8:44], expected)
    assert obs[8] == pytest.approx(0.31, abs=1e-12)

    hidden = next(a for a in others if a.agent_id == 31)
    _, isolated = scans(scene, ego, [hidden], spec)
    beams = isolated < 6
    assert beams.any()
    assert (phys[beams] < isolated[beams]).all()
    assert ids(ego, [hidden], spec) == [31]
    assert ids(ego, [core.Agent(31, (-0.25, 7.5, -pi / 2), 0.17)], spec) == []


def test_fixture_replay_native_and_python_bitwise(scene):
    build = THESIS / "build/talos_core"
    output = subprocess.check_output(
        [build / "obs_replay", build / "scene_4nbrs.txt", "--dump"], text=True
    )
    native = np.array([float.fromhex(v) for v in output.splitlines()])
    assert native.shape == (56,)
    for _ in range(10):
        assert replay(scene).values.tobytes() == native.tobytes()


def test_radius_tie_break_cap_and_permutation():
    spec = core.MapSpec()
    ego = core.Agent(0, (0, 0, 0), 0)
    others = [core.Agent(i, (0, y, 0), 0) for i, y in [(20, -1), (10, 1), (30, 2), (40, 3)]]
    for order in itertools.permutations(others):
        assert ids(ego, order, spec) == [10, 20, 30]
    assert ids(ego, [others[-1]], spec) == [40]
    # R_nb = 6.0 m on chassis-chassis distance (agents off every arm lane).
    assert ids(ego, [core.Agent(50, (0, 5.9, 0), 0)], spec) == [50]
    assert ids(ego, [core.Agent(51, (0, 6.1, 0), 0)], spec) == []
    # Chassis distance differs from base distance when headings are opposite.
    assert ids(ego, [core.Agent(52, (0, 0.2, 0), 0)], spec) == [52]
    assert ids(ego, [core.Agent(53, (0, 5.9, pi), 0)], spec) == [53]
    assert ids(ego, [core.Agent(54, (0, 6.1, pi), 0)], spec) == []


def test_inbound_filter_keeps_column_head_and_immediate_leader_only():
    spec = core.MapSpec()
    head = core.Agent(10, (-0.25, 2.5, -pi / 2), 0.2)      # head of N column
    second = core.Agent(11, (-0.25, 3.2, -pi / 2), 0.2)    # behind the head
    other_head = core.Agent(20, (3.0, 0.25, pi), 0.2)      # head of E column
    other_second = core.Agent(21, (3.7, 0.25, pi), 0.2)
    ego = core.Agent(0, (0.0, 0.0, 0.0), 0.0)
    assert ids(ego, [second, head, other_second, other_head], spec) == [10, 20]

    # Ego on the E inbound column: its immediate leader is kept; non-head
    # followers on N are still dropped, the N head is kept.
    ego_e = core.Agent(30, (4.4, 0.25, pi), 0.2)
    ahead = core.Agent(31, (3.7, 0.25, pi), 0.2)
    ahead_head = core.Agent(32, (3.0, 0.25, pi), 0.2)
    assert ids(ego_e, [ahead_head, ahead, second, head], spec) == [31, 32, 10]
    # A vehicle behind ego on the same column is not relevant.
    behind = core.Agent(33, (5.1, 0.25, pi), 0.2)
    assert 33 not in ids(ego_e, [behind, ahead, ahead_head], spec)
    # Inside Z1 vehicles stay eligible.
    inside = core.Agent(40, (0.3, 0.9, 0), 0.1)
    assert ids(ego, [inside, second, head], spec) == [40, 10]


@pytest.mark.parametrize("heading", [0, pi / 2, pi, -pi / 2])
def test_only_immediate_exited_leader_is_relevant(heading):
    spec = core.MapSpec()
    c, s = cos(heading), sin(heading)

    def outbound(i, along, right=0.25):
        return core.Agent(i, (along * c + right * s, along * s - right * c, heading), 0.2)

    ego = outbound(1, 1.8)
    leader, following, behind = outbound(2, 2.3), outbound(3, 2.8), outbound(4, 1.6)
    assert ids(ego, [following, behind, leader, ego], spec) == [2]


def test_exit_uses_trailing_footprint_and_travel_direction():
    spec = core.MapSpec()
    ego = core.Agent(0, (0, 0, 0), 0)
    touch = spec.b + spec.length / 2 - spec.chassis_offset
    assert ids(ego, [core.Agent(1, (touch, -0.25, 0), 0)], spec) == [1]
    assert ids(ego, [core.Agent(1, (touch + 1e-5, -0.25, 0), 0)], spec) == []
    assert ids(ego, [core.Agent(2, (2.0, 0.25, pi), 0)], spec) == [2]


def test_explicit_velocity_padding_and_sector_cap():
    ego = core.Agent(1, (0, 0, pi / 2), 0, velocity_world=(1, 2))
    neighbor = core.Agent(2, (1, 0, pi), 0, velocity_world=(3, 5))
    empty = np.full(360, 10)
    result = core.build_obs56(ego, [neighbor], core.MapSpec(), ego.base, [0]*5, empty, empty)
    np.testing.assert_array_equal(result.values[8:44], np.full(36, 6))
    np.testing.assert_allclose(result.values[44:48], [0, -0.91, 3, -2], atol=1e-14)
    np.testing.assert_array_equal(result.values[48:], np.zeros(8))


@pytest.mark.parametrize("delta, expected", [
    (-pi, pi), (pi, pi), (5 * pi / 2, pi / 2), (-5 * pi / 2, -pi / 2),
])
def test_goal_heading_wrap_and_empty_neighborhood(delta, expected):
    ego = core.Agent(1, (0.2, -0.3, 0.5), 0)
    scan = np.full(360, 6)
    goal = (ego.base.x, ego.base.y, ego.base.theta + delta)
    obs = core.build_obs56(ego, [], core.MapSpec(), goal, [0] * 5, scan, scan).values
    assert obs[7] == pytest.approx(expected)
    np.testing.assert_array_equal(obs[44:], np.zeros(12))
