"""SIM-1 rollout acceptance and E1 pairing checks."""

from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from ml.eval import rollout
from ml.models.policy import PolicyNet, denormalize_actions, normalize_obs
from ml.train_bc import train_bc
from sim2d.arbiter import NominalArbiter
from sim2d.expert import expert_command
from sim2d.scenario import seed_for_split
from sim2d.sim import AdmissionFailure, EpisodeResult, Status, Tick
from sim2d.vehicle import Vehicle


@pytest.fixture(scope="module")
def admitted_scenarios():
    return (
        rollout.select_admitted_scenarios(2, 10, start_index=0, index_step=2)
        + rollout.select_admitted_scenarios(5, 10, start_index=1, index_step=2)
    )


def test_expert_policy_replays_twenty_episodes_exactly(admitted_scenarios):
    rng = np.random.default_rng(0)

    def replay_expert(state, _obs56, context):
        return expert_command(
            Vehicle(context.world.vehicle, state, rng=rng), context.route, context.world,
            lease=context.lease, arbiter=context.arbiter, leader=context.leader,
        )

    reference = rollout.evaluate_policy(admitted_scenarios, None)
    report = rollout.evaluate_policy(admitted_scenarios, replay_expert)
    assert report == reference  # Includes outcomes, arrival times and all trajectory hashes.
    assert report.overall.n_episodes == 20
    assert report.by_n[2].n_episodes == report.by_n[5].n_episodes == 10
    assert report.overall.n_paired_success > 0
    assert all(ep.last_arrival_time > 0 and ep.normalized_time == 1.0 for ep in report.episodes if ep.success)
    for ep in report.episodes:
        index = ep.seed - 9_000_000
        assert 0 <= index < 1_000_000
        assert index % 2 == (ep.n_agents == 5)


def _episode_result(scenario, *, status=Status.SUCCESS, tick=49, rejected=False):
    frame = Tick(tick, NominalArbiter().snapshot(), ())
    outcomes = {agent.agent_id: status for agent in scenario.agents}
    failure = AdmissionFailure(0, 0, False, ()) if rejected else None
    return EpisodeResult(scenario, (frame,), outcomes, failure)


def test_e1_baseline_uses_first_fifty_admitted_per_parity(monkeypatch):
    attempted = {2: [], 5: []}
    rejected = {2: {0, 4}, 5: {3, 5, 13}}

    def run_expert(scenario, policy_fn):
        assert policy_fn is None
        n = len(scenario.agents)
        index = scenario.episode_seed - 9_000_000
        attempted[n].append(index)
        return _episode_result(scenario, rejected=index in rejected[n])

    monkeypatch.setattr(rollout, "run_episode", run_expert)
    scenarios = rollout.select_e1_baseline_scenarios()
    assert len(scenarios) == 100
    for n, parity, group in ((2, 0, scenarios[:50]), (5, 1, scenarios[50:])):
        candidates = list(range(parity, parity + 2 * (50 + len(rejected[n])), 2))
        assert attempted[n] == candidates
        assert [(item.expert.n_agents, item.expert.seed) for item in group] == [
            (n, 9_000_000 + i) for i in candidates if i not in rejected[n]
        ]
        assert all(item.expert.admitted and item.expert.last_arrival_time == 1.0 for item in group)


def test_split_checks_run_before_any_simulation_or_checkpoint_load(monkeypatch):
    monkeypatch.setattr(rollout, "run_episode", lambda scenario, policy_fn: _episode_result(scenario))
    valid, = rollout.select_admitted_scenarios(2, 1)
    assert valid.scenario.episode_seed == 9_000_000

    def unexpected(*args, **kwargs):
        pytest.fail("split validation must precede simulation and checkpoint loading")

    monkeypatch.setattr(rollout, "run_episode", unexpected)
    monkeypatch.setattr(rollout.torch, "load", unexpected)
    for split in ("train", "val", "test", "unknown", "heldout_n10"):
        with pytest.raises(ValueError, match="split"):
            rollout.select_admitted_scenarios(10, 1, split=split)
        with pytest.raises(ValueError, match="split"):
            rollout.evaluate_policy((valid,), "checkpoint.pt", split=split)
    for split in ("train", "val", "test"):
        with pytest.raises(ValueError, match="split"):
            rollout.select_admitted_scenarios(10, 1, split=split, allow_heldout_n10=True)
        with pytest.raises(ValueError, match="split"):
            rollout.evaluate_policy((valid,), "checkpoint.pt", split=split, allow_heldout_n10=True)
    forbidden = [seed_for_split(split, 0) for split in ("train", "val", "test", "heldout_n10")]
    for seed in (*forbidden, 8_999_999, 10_000_000):
        invalid = replace(valid, scenario=replace(valid.scenario, episode_seed=seed))
        with pytest.raises(ValueError, match="outside rollout_eval"):
            rollout.evaluate_policy((valid, invalid), "checkpoint.pt", workers=2)
    for index in (-1, 1_000_000):
        with pytest.raises(ValueError, match="start_index"):
            rollout.select_admitted_scenarios(2, 1, start_index=index)


def test_heldout_n10_requires_explicit_opt_in_for_selection_and_evaluation(monkeypatch):
    monkeypatch.setattr(rollout, "run_episode", lambda scenario, policy_fn: _episode_result(scenario))
    heldout = dict(split="heldout_n10", allow_heldout_n10=True)
    scenarios = rollout.select_admitted_scenarios(10, 1, **heldout)
    with pytest.raises(ValueError, match="outside rollout_eval"):
        rollout.evaluate_policy(scenarios, None, allow_heldout_n10=True)
    with pytest.raises(ValueError, match="split"):
        rollout.evaluate_policy(scenarios, None, split="heldout_n10")
    with pytest.raises(ValueError, match="N=10"):
        rollout.select_admitted_scenarios(5, 1, **heldout)
    report = rollout.evaluate_policy(scenarios, lambda *_: (0.0, 0.0), **heldout)
    assert report.episodes[0].seed == 4_000_000
    assert report.by_n[10].n_episodes == 1


def test_metric_denominators_include_all_policy_outcomes(monkeypatch):
    def run_expert(scenario, policy_fn):
        assert policy_fn is None
        index = scenario.episode_seed - 9_000_000
        status = Status.TIMEOUT if index == 1 else Status.SUCCESS
        return _episode_result(scenario, status=status, tick=99 if index == 5 else 49)

    monkeypatch.setattr(rollout, "run_episode", run_expert)
    scenarios = (
        rollout.select_admitted_scenarios(2, 2, start_index=0, index_step=2)
        + rollout.select_admitted_scenarios(5, 3, start_index=1, index_step=2)
    )
    assert not scenarios[2].expert.success  # Admission is independent of the expert's outcome.

    def policy(*_):
        return 0.0, 0.0

    def run_policy(scenario, policy_fn):
        assert policy_fn is policy
        index = scenario.episode_seed - 9_000_000
        if index == 0:
            return _episode_result(scenario, tick=99, rejected=True)
        if index == 2:
            result = _episode_result(scenario, status=Status.DEADLOCK)
            return replace(result, outcomes=result.outcomes | {0: Status.COLLIDED})
        if index == 3:
            return _episode_result(scenario, status=Status.TIMEOUT)
        return _episode_result(scenario, tick=149)

    monkeypatch.setattr(rollout, "run_episode", run_policy)
    report = rollout.evaluate_policy(scenarios, policy)
    assert [ep.seed - 9_000_000 for ep in report.episodes] == [0, 2, 1, 3, 5]
    assert not report.episodes[0].admitted and report.episodes[0].success
    assert [ep.last_arrival_time for ep in report.episodes] == [2.0, None, 3.0, None, 3.0]
    assert [ep.normalized_time for ep in report.episodes] == [2.0, None, None, None, 1.5]
    assert report.overall == rollout.AggregateMetrics(5, 3 / 5, 1 / 5, 1 / 5, 1 / 5, 8 / 3, 1.75, 2)
    assert report.by_n[2] == rollout.AggregateMetrics(2, 0.5, 0.5, 0.5, 0.0, 2.0, 2.0, 1)
    assert report.by_n[5] == rollout.AggregateMetrics(3, 2 / 3, 0.0, 0.0, 1 / 3, 3.0, 1.5, 1)


@pytest.fixture
def norm():
    return dict(mean=[0.25] * 56, std=[0.5] * 56, v_max=0.50, delta_max=0.4614)


def test_model_wrapper_uses_only_normalized_obs56_in_eval_mode(monkeypatch, norm):
    obs = np.linspace(-1.0, 1.0, 56)
    obs.setflags(write=False)
    expected_input = normalize_obs(torch.tensor(obs, dtype=torch.float32), norm)
    output = torch.tensor([0.8, -0.3])

    class CheckedPolicy(PolicyNet):
        def forward(self, normalized):
            assert not self.training and not torch.is_grad_enabled()
            torch.testing.assert_close(normalized, expected_input, rtol=0, atol=0)
            return output

    monkeypatch.setattr(rollout, "run_episode", lambda scenario, policy_fn: _episode_result(scenario))
    scenarios = rollout.select_admitted_scenarios(2, 1)

    def run_model(scenario, policy_fn):
        assert policy_fn(object(), obs, object()) == tuple(denormalize_actions(output, norm).tolist())
        return _episode_result(scenario)

    monkeypatch.setattr(rollout, "run_episode", run_model)
    model = CheckedPolicy()
    threads = torch.get_num_threads()
    report = rollout.evaluate_policy(scenarios, model, norm=norm)
    assert report.overall.normalized_time == 1.0
    assert model.training and torch.get_num_threads() == threads


def test_model_and_training_checkpoint_match_serial_and_parallel(admitted_scenarios, norm, tmp_path):
    train = tmp_path / "dataset" / "train"
    train.mkdir(parents=True)
    frames_per_episode = 512
    rows = [dict(ep_id=i, split="train", C=i / 3, n_frames=frames_per_episode) for i in range(3)]
    (train.parent / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (train.parent / "norm.json").write_text(json.dumps(norm))
    frames = frames_per_episode * len(rows)
    rng = np.random.default_rng(8)
    np.savez(
        train / "shard_000.npz",
        obs56=rng.normal(0.25, 0.5, (frames, 56)).astype(np.float32),
        act=rng.uniform([0.0, -norm["delta_max"]], [norm["v_max"], norm["delta_max"]], (frames, 2)).astype(np.float32),
        ep_id=np.repeat(np.arange(len(rows)), frames_per_episode),
    )
    output = tmp_path / "bc"
    summary = train_bc(train.parent, output, regime="Uniform", seed=3)
    checkpoint = output / summary["checkpoints"][-1]["path"]
    model = PolicyNet()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"])

    scenarios = tuple(admitted_scenarios[i] for i in (10, 0, 11, 1))
    serial = rollout.evaluate_policy(scenarios, model, norm=norm, workers=1)
    assert [(ep.n_agents, ep.seed) for ep in serial.episodes] == [
        (len(item.scenario.agents), item.scenario.episode_seed) for item in scenarios
    ]
    assert serial == rollout.evaluate_policy(scenarios, model, norm=norm, workers=2)
    assert serial == rollout.evaluate_policy(scenarios, checkpoint, workers=1)
    assert serial == rollout.evaluate_policy(scenarios, str(checkpoint), workers=2)
