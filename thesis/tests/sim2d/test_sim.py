from itertools import combinations, pairwise

import numpy as np
import pytest
import talos_py

from sim2d.arbiter import Phase
from sim2d.collision import footprint_from_base
from sim2d.scenario import AgentScenario, Scenario, sample_scenario, seed_for_split, seed_ranges
from sim2d.sim import AdmissionExhausted, AdmissionFailure, Status, run_admitted_episode, run_episode
from sim2d.world import ARMS, OUTWARD, Pose, World


def _pose(state):
    return Pose(state.x, state.y, state.theta)


def test_sampled_episode_replays_complete_trajectory():
    seed = seed_for_split("train", 6)
    runs = [run_episode(sample_scenario(seed, 4)) for _ in range(3)]
    assert all(run.success and len(run.ticks) > 500 for run in runs)
    assert runs[0].scenario == runs[1].scenario == runs[2].scenario
    hashes = {run.trajectory_sha256() for run in runs}
    assert len(hashes) == 1
    assert len(next(iter(hashes))) == 64


def test_observation_geometry_is_held_and_proprioception_is_measured_each_tick(monkeypatch):
    calls = []
    build_obs56 = talos_py.build_obs56

    def record_build(*args):
        calls.append(args[0].agent_id)
        return build_obs56(*args)

    monkeypatch.setattr(talos_py, "build_obs56", record_build)
    scenario = Scenario(42, (AgentScenario(0, "S", "S", 0.1),), 0.0, "NE")
    result = run_episode(scenario)
    assert result.success
    world = World(scenario.quadrant)
    first = result.ticks[0].agents[0]
    clean = talos_py.raycast(world.laser_pose(_pose(first.state)), world.static_segments, [])
    np.testing.assert_array_equal(first.scan360, clean)
    assert np.any(first.obs56[8:44] != talos_py.decimate36(first.scan360))
    assert len(calls) == sum(frame.tick % 5 == 0 for frame in result.ticks)

    changed_geometry = []
    for prev_frame, frame in pairwise(result.ticks):
        previous, current = prev_frame.agents[0], frame.agents[0]
        assert current.obs56.shape == (56,)
        assert np.all((world.r_min <= current.obs56[8:44]) & (current.obs56[8:44] <= world.r_max))
        assert current.scan_tick == frame.tick - frame.tick % 5
        assert np.all(current.obs56[:3] != previous.obs56[:3])
        np.testing.assert_array_equal(current.obs56[3:5], previous.u_app)
        changed = not np.array_equal(current.obs56[5:56], previous.obs56[5:56])
        if changed:
            changed_geometry.append(frame.tick)
        if frame.tick % 5:
            assert not changed
            assert current.scan360 is previous.scan360
    assert changed_geometry and all(tick % 5 == 0 for tick in changed_geometry)


def test_simultaneous_four_arm_arrivals_finish_in_rank_order():
    scenario = Scenario(42, tuple(
        AgentScenario(agent_id, arm, maneuver, 0.10)
        for agent_id, (arm, maneuver) in enumerate(zip(ARMS, "SLRS"))
    ), 0.0, "NE")
    result = run_episode(scenario)
    assert result.success and not result.deadlock
    assert result.outcomes == dict.fromkeys(range(4), Status.SUCCESS)
    assert result.ticks[0].arbiter.pending.keys() == {0, 2, 3}
    assert result.admission_failure == AdmissionFailure(0, 1, True, (3,))

    world = World(scenario.quadrant)
    grants = {}
    for frame in result.ticks:
        zone = frame.arbiter.zones["Z1"]
        if zone.lease is not None:
            grants.setdefault(zone.gen, zone.holder)
        in_z1 = [step.agent_id for step in frame.agents
                 if world.intersects_z1(_pose(step.next_state))]
        assert len(in_z1) <= 1
        if in_z1:
            assert zone.phase == Phase.OCCUPIED and zone.holder == in_z1[0]
        for step in frame.agents:
            spec = scenario.agents[step.agent_id]
            if world.crossed_stop_line(spec.entry, _pose(step.state), _pose(step.next_state)):
                assert zone.phase == Phase.OCCUPIED and zone.holder == step.agent_id
            if step.status == Status.SUCCESS:
                route = world.routes[spec.entry, spec.maneuver]
                dx, dy = OUTWARD[route.exit]
                assert step.state.x * dx + step.state.y * dy < world.b + world.A
                assert step.next_state.x * dx + step.next_state.y * dy >= world.b + world.A
    assert list(grants.values()) == [1, 2, 3, 0]
    assert result.ticks[-1].arbiter.zones["Z1"].phase == Phase.FREE
    for previous, current in pairwise(result.ticks):
        holder = previous.arbiter.zones["Z1"].holder
        if holder is not None and holder != current.arbiter.zones["Z1"].holder:
            step = next(step for step in previous.agents if step.agent_id == holder)
            assert world.exited_z1(_pose(step.state), _pose(step.next_state))


def test_sampling_and_split_seed_ranges():
    bases = {
        "train": 1_000_000, "val": 2_000_000, "test": 3_000_000,
        "heldout_n10": 4_000_000, "rollout_eval": 9_000_000,
    }
    ranges = seed_ranges()
    assert ranges.keys() == bases.keys()
    for split, base in bases.items():
        assert seed_for_split(split, 0) == base
        assert seed_for_split(split, 999_999) == base + 999_999
        for index in (-1, 1_000_000):
            with pytest.raises(ValueError):
                seed_for_split(split, index)
    for a, b in combinations(ranges.values(), 2):
        assert max(a.start, b.start) >= min(a.stop, b.stop)

    scenario = sample_scenario(seed_for_split("heldout_n10", 0), 10)
    assert len(scenario.agents) == 10
    assert 0.0 <= scenario.sigma_drift <= 0.15
    assert scenario.quadrant in {"NE", "SE", "SW", "NW"}
    world = World(scenario.quadrant)
    for arm in ARMS:
        queue = [agent for agent in scenario.agents if agent.entry == arm]
        assert not queue or queue[0].start_gap <= world.d_app
        assert all(follower.start_gap - head.start_gap >= 0.51 for head, follower in pairwise(queue))
    for agent in scenario.agents:
        assert 0.0 <= agent.start_delay <= 3.0
        assert agent.maneuver in {"S", "L", "R"}


def test_admission_retry_counts_every_rejected_seed():
    with pytest.raises(AdmissionExhausted) as caught:
        run_admitted_episode(4, "train", 6, max_attempts=1)
    assert caught.value.rejections == 1

    first = run_admitted_episode(4, "train", 6)
    second = run_admitted_episode(4, "train", 6)
    for episode in (first, second):
        assert episode.admitted and episode.success
        assert episode.rejections == 1
        assert episode.scenario.episode_seed == seed_for_split("train", 7)
    assert first.trajectory_sha256() == second.trajectory_sha256()


def test_hidden_landmark_rejects_even_a_single_candidate_and_retry_stays_in_split(monkeypatch):
    world = World("NE")
    spec = AgentScenario(0, "E", "S", world.d_app)
    attempted = []

    def sample(seed, n_agents):
        attempted.append(seed)
        return Scenario(seed, (spec,), 0.0, world.quadrant)

    monkeypatch.setattr("sim2d.sim.sample_scenario", sample)
    episode = run_episode(Scenario(42, (spec,), 0.0, world.quadrant), lambda *_: (0.0, 0.0))
    assert episode.admission_failure == AdmissionFailure(0, 0, False, ())
    assert episode.deadlock and len(episode.ticks) == 500

    with pytest.raises(AdmissionExhausted) as caught:
        run_admitted_episode(1, "train", 999_999)
    assert caught.value.rejections == 1
    assert attempted == [seed_for_split("train", 999_999)]


def test_injected_policy_respects_start_delay_and_timeout():
    scenario = Scenario(42, (AgentScenario(0, "S", "S", 0.1, 0.031),), 0.0, "NE")
    first_call = []

    def crawl(state, obs, context):
        if not first_call:
            first_call.append(context.tick)
            assert state.v_act == 0.0 and np.all(obs[3:5] == 0.0)
            assert context.lease.agent == context.agent_id == 0
        return 0.025, 0.0

    result = run_episode(scenario, crawl)
    assert first_call == [2]
    assert result.outcomes == {0: Status.TIMEOUT}
    assert len(result.ticks) == (30 + 9) * 50


def test_wall_collision_freezes_vehicle_but_leaves_it_in_lidar():
    scenario = Scenario(42, (AgentScenario(0, "N", "S", 0.1),
                             AgentScenario(1, "N", "S", 0.7)), 0.0, "NE")

    def steer_into_wall(_state, _obs, context):
        return (1.0, 1.0) if context.agent_id == 0 else (0.0, 0.0)

    result = run_episode(scenario, steer_into_wall)
    assert result.outcomes == {0: Status.COLLIDED, 1: Status.DEADLOCK}
    first = result.ticks[0].agents[0]
    assert first.u_app == (0.5, 0.4614)
    collision = next(frame.agents[0] for frame in result.ticks
                     if frame.agents[0].status == Status.COLLIDED)
    assert collision.next_state.v_act == 0.0
    world = World(scenario.quadrant)
    box = footprint_from_base(_pose(collision.next_state), world.vehicle)
    for frame in result.ticks[-20::5]:
        (ego,) = frame.agents
        assert ego.agent_id == 1
        origin = world.laser_pose(_pose(ego.state))
        expected = talos_py.raycast(origin, world.static_segments, [box])
        np.testing.assert_allclose(ego.scan360, expected, rtol=0, atol=1e-12)
        assert np.any(expected < talos_py.raycast(origin, world.static_segments, []))


def test_vehicle_collision_freezes_both_agents_on_the_same_tick():
    scenario = Scenario(42, (AgentScenario(0, "N", "S", 0.1),
                             AgentScenario(1, "N", "S", 0.7)), 0.0, "NE")

    def rear_end(_state, _obs, context):
        return (0.4 * context.agent_id, 0.0)

    result = run_episode(scenario, rear_end)
    assert result.outcomes == {0: Status.COLLIDED, 1: Status.COLLIDED}
    assert all(step.status == Status.COLLIDED and step.next_state.v_act == 0.0
               for step in result.ticks[-1].agents)
