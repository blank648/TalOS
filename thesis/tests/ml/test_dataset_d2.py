"""CCR05-02 label, sampling, admission, and provenance contracts."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ml.dataset import generate_d2 as d2
from ml.dataset.generate import phase_for_agent
from ml.dataset.schema import FRAME_STRIDE, SHARD_FIELDS
from sim2d import dart
from sim2d.params import load_vehicle_params
from sim2d.scenario import sample_scenario, seed_for_split
from sim2d.sim import run_episode
from sim2d.vehicle import VehicleState


def test_clean_labels_and_previous_applied_steering(monkeypatch):
    scenario = sample_scenario(seed_for_split("train", 0), 1)
    params = load_vehicle_params()
    # A state-dependent target near the limit exercises both saturation and clean supervision.
    def command(vehicle, *args, **kwargs):
        return 0.3, params.delta_max_cmd - 0.02 + 0.01 * vehicle.state.v_act

    monkeypatch.setattr(dart, "expert_command", command)
    expert = dart.DartExpert(scenario)
    result = run_episode(scenario, policy_fn=expert)
    _, raw = d2._encode_episode(result, "train")
    saved = d2.select_frames(raw, scenario, expert.labels, 0.125, params.dt)
    by_tick = dict(zip(saved["tick"], saved["act"], strict=True))
    previous, changed, saturated = 0.0, False, False
    for frame in result.ticks:
        step, = frame.agents
        assert step.obs56[4] == previous
        previous = step.u_app.delta
        if frame.tick in by_tick:
            target = 0.3, params.delta_max_cmd - 0.02 + 0.01 * step.state.v_act
            np.testing.assert_array_equal(by_tick[frame.tick], np.float32(target))
            changed |= previous != target[1]
            saturated |= previous == params.delta_max_cmd
    assert changed and saturated


def test_fresh_expert_per_episode_and_ten_tick_windows(monkeypatch):
    params = load_vehicle_params()
    monkeypatch.setattr(dart, "expert_command", lambda *args, **kwargs: (0.3, 0.0))
    def trace(seed):
        scenario = sample_scenario(seed, 2)
        expert = dart.DartExpert(scenario)
        values = []
        for tick in range(31):
            current = []
            for agent in (0, 1):
                ctx = SimpleNamespace(tick=tick, agent_id=agent, route=None, lease=None,
                                      arbiter=None, leader=None, world=SimpleNamespace(vehicle=params))
                current.append(expert(VehicleState(), np.zeros(56), ctx).delta)
            values.append(current)
        return np.array(values)

    for seed in (1000000, 1000001, 1000000):
        actual = trace(seed)
        for agent in (0, 1):
            rng = np.random.default_rng([seed, agent, 0, 0xDA47])
            expected = np.repeat(0.08 * rng.standard_normal(4), 10)[:31]
            np.testing.assert_array_equal(actual[:, agent], expected)


def test_inclusive_d1_selector_aligns_all_fields():
    scenario = sample_scenario(1000000, 2)
    dt = load_vehicle_params().dt
    phases = [phase_for_agent(scenario.episode_seed, i) for i in (0, 1)]
    ticks = np.array([phases[i] + offset * FRAME_STRIDE for offset in range(3) for i in (0, 1)])
    agents = np.tile([0, 1], 3)
    specs = tuple(replace(a, start_delay=ticks[2 + a.agent_id] * dt) for a in scenario.agents)
    scenario = replace(scenario, agents=specs)
    raw = {name: np.full((len(ticks), *shape), 0, dtype=dtype)
           for name, (dtype, shape) in SHARD_FIELDS.items()}
    for field in raw.values():
        for i in range(len(ticks)):
            field[i] = i
    raw.update(tick=ticks, agent_id=agents)
    labels = {(t, a): (t, a) for t, a in zip(ticks, agents, strict=True)}
    actual = d2.select_frames(raw, scenario, labels, 1 / 3, dt)
    assert actual.keys() == SHARD_FIELDS.keys()
    for name in actual:
        expected = raw[name][2:].copy()
        if name == "act":
            expected[:] = np.column_stack((ticks[2:], agents[2:]))
        if name == "C":
            expected.fill(np.float32(1 / 3))
        np.testing.assert_array_equal(actual[name], expected)


def test_exhaustion_fails_and_all_rejections_are_logged(monkeypatch):
    base = seed_for_split("train", 0)
    # Reserve index 1 for the later fleet, so only 2 and 3 can replace index 0.
    rows = [dict(ep_id=base, N=1), dict(ep_id=base + 1, N=2)]
    admitted = d2.run_admitted_episode
    def eligible(n, split, index, *, max_attempts):
        assert max_attempts == 1
        if index == 2:
            raise d2.AdmissionExhausted(split, index, 1)
        return admitted(n, split, index, max_attempts=1)

    score = d2.asdict(d2.score_difficulty(sample_scenario(base, 1)))
    rows[0].update(score)
    experts = []
    def collision(scenario, *, policy_fn):
        experts.append(policy_fn)
        return SimpleNamespace(admitted=True, outcomes={0: d2.Status.COLLIDED}, admission_failure=None)

    monkeypatch.setattr(d2, "run_admitted_episode", eligible)
    monkeypatch.setattr(d2, "run_episode", collision)
    attempts = []
    with pytest.raises(d2.TrainExhausted, match=r"N=1: accepted 0/1"):
        for attempt, arrays in d2.collect(rows, {1: 1, 2: 1}, range(base, base + 4), 2,
                                          lambda jobs: map(d2._attempt, jobs)):
            assert arrays is None and not attempt["accepted"]
            attempts.append(attempt)
    assert [r["split_index"] for r in attempts] == [0, 2, 3]
    assert [r["reason"] for r in attempts] == ["dart_collision", "nominal_inadmissible", "dart_collision"]
    assert attempts[1]["collection"] is None
    assert len(experts) == 2 and experts[0] is not experts[1]


def test_generator_checks_prereg_before_first_write(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    def refuse(*, require_empty):
        assert require_empty is True and list(data.iterdir()) == []
        raise ValueError("prereg refused")
    monkeypatch.setattr(d2, "THESIS", tmp_path)
    monkeypatch.setattr(d2, "check_ccr05_prereg", refuse)
    with pytest.raises(ValueError, match="prereg refused"):
        d2.generate(1)
    assert list(data.iterdir()) == []


def test_deterministic_replay():
    job = 1, 0, None
    first, a = d2._attempt(job)
    second, b = d2._attempt(job)
    assert first == second and first["accepted"]
    for field in SHARD_FIELDS:
        np.testing.assert_array_equal(a[field], b[field])
    phase = phase_for_agent(first["ep_id"], 0)
    assert np.all(a["tick"] % FRAME_STRIDE == phase)
