"""Frozen-lot ingress and independent physical and admissibility outcomes."""

from dataclasses import asdict

import pytest

from experiments.e1_curriculum import run_e1_v2 as runner
from experiments.e1_curriculum.report_e1_v2 import E1, E2, block_metrics
from ml.eval import rollout
from sim2d import sim
from sim2d.scenario import sample_scenario


def test_official_runner_consumes_loader_ids_without_selection(monkeypatch, tmp_path):
    lots = {
        E1: [(n, 9_900_000 + 2 * i + offset) for i in reversed(range(50)) for offset, n in enumerate((5, 2))],
        E2: [(10, 4_900_000 + i) for i in reversed(range(80))],
    }
    provenance = {"execution_commit": "sentinel"}
    loader_calls, rollouts, published = [], [], []

    def load(*, require_empty):
        loader_calls.append(require_empty)
        assert require_empty is False
        return provenance, lots

    def forbidden(*args, **kwargs):
        pytest.fail("The official runner must not select or substitute scenario IDs")

    def evaluate(ids, checkpoint, *, split, checkpoint_sha256, executor):
        assert ids is lots[split]
        rollouts.append((split, checkpoint, list(ids)))
        return tuple(rollout.FixedEpisodeMetrics(n, seed, True, False, False, False, None, 1.0)
                     for n, seed in ids)

    checkpoint = tmp_path / "policy.pt"
    checkpoint.write_bytes(b"sentinel checkpoint")
    paths = {(regime, seed, u): checkpoint for regime, seed in runner.POLICIES for u in runner.EVAL_UPDATES}
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    monkeypatch.setattr(runner, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(runner, "check_ccr05_prereg", load)
    monkeypatch.setattr(runner, "_check_execution", lambda commit: None)
    monkeypatch.setattr(runner, "_checkpoint_paths", lambda: paths)
    monkeypatch.setattr(runner, "_publish_results", published.append)
    monkeypatch.setattr(runner, "evaluate_fixed_lot", evaluate)
    monkeypatch.setattr(rollout, "select_admitted_scenarios", forbidden)
    monkeypatch.setattr(rollout, "select_e1_baseline_scenarios", forbidden)
    monkeypatch.setattr(sim, "run_admitted_episode", forbidden)

    runner.run(workers=1)

    assert loader_calls == [False]
    assert len(rollouts) == 182
    assert rollouts[:2] == [(split, None, lots[split]) for split in (E1, E2)]
    assert sum(split == E1 for split, _, _ in rollouts[2:]) == 165
    assert sum(split == E2 for split, _, _ in rollouts[2:]) == 15
    assert all(path == checkpoint and ids == lots[split] for split, path, ids in rollouts[2:])
    summary, = published
    assert summary["provenance"] is provenance
    for block, (split, _, ids) in zip(summary["evaluations"], rollouts, strict=True):
        assert block["split"] == split
        assert [(row["n_agents"], row["seed"]) for row in block["episodes"]] == ids

    monkeypatch.setattr(runner, "evaluate_fixed_lot", forbidden)
    runner.run(workers=1)
    assert loader_calls == [False, False]
    assert published == [summary, summary]


@pytest.mark.parametrize(("wall", "robots", "expected"), [
    (False, False, None), (True, False, "wall"), (False, True, "robot_robot"),
    (True, True, "simultaneous"), (True, False, "wall_then_robot"),
])
def test_sim_records_contacts_on_the_first_tick_only(monkeypatch, wall, robots, expected):
    simulation = sim._Simulation(sample_scenario(9_900_001, 3), None)
    simulation.max_ticks = 2
    tick, first_box = -1, True
    arbitrate = simulation._arbitrate

    def track_tick(current, *args):
        nonlocal tick, first_box
        tick, first_box = current, True
        return arbitrate(current, *args)

    def intersects_wall(*_):
        nonlocal first_box
        hit = tick == 0 and wall and first_box
        first_box = False
        return hit

    monkeypatch.setattr(simulation, "_arbitrate", track_tick)
    monkeypatch.setattr(sim, "obb_intersects_segment", intersects_wall)
    monkeypatch.setattr(sim, "obb_intersects_obb", lambda *_: robots if tick == 0 else expected == "wall_then_robot")
    result = simulation.run(stop_on_rejection=False)
    if expected == "wall_then_robot":
        assert all(status == sim.Status.COLLIDED for status in result.outcomes.values())
        expected = "wall"
    assert result.first_contact == expected


def test_fixed_rollout_keeps_success_after_admissibility_violation(monkeypatch):
    ids = [(5, 9_900_006), (2, 9_900_003), (5, 9_900_001)]
    policy = object()

    def run_episode(scenario, policy_fn):
        assert policy_fn in (None, policy)
        status = sim.Status.SUCCESS
        failure = None
        if policy_fn is policy:
            if scenario.episode_seed == ids[0][1]:
                failure = sim.AdmissionFailure(0, 0, False, ())
            if scenario.episode_seed == ids[1][1]:
                status = sim.Status.DEADLOCK
        tick = 4 if policy_fn is None else 9
        return sim.EpisodeResult(scenario, (sim.Tick(tick, sim.NominalArbiter().snapshot(), ()),),
                                 {a.agent_id: status for a in scenario.agents}, failure)

    class InlineExecutor:
        map = staticmethod(map)

    monkeypatch.setattr(rollout, "run_episode", run_episode)
    monkeypatch.setattr(rollout, "_fixed_policy", lambda *args: policy)
    options = dict(split=E1, executor=InlineExecutor())
    expert = rollout.evaluate_fixed_lot(ids, None, checkpoint_sha256=None, **options)
    learner = rollout.evaluate_fixed_lot(ids, runner.RUNS / "policy.pt", checkpoint_sha256="test", **options)
    assert [(ep.n_agents, ep.seed) for ep in learner] == ids
    groups = block_metrics(list(map(asdict, learner)), list(map(asdict, expert)))
    assert groups["5"]["physical_success"] == 1.0
    assert groups["5"]["admissibility_violation"] == groups["5"]["success_and_admissible"] == 0.5
    assert groups["5"]["normalized_time"] == 2.0 and groups["5"]["eligible_pairs"] == 2
    assert groups["2"]["normalized_time"] is None and groups["2"]["eligible_pairs"] == 0
    assert groups["2"]["deadlock"] == 1.0
