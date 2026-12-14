"""CCR06-04 protocol, metric and audit regressions."""

from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.e3_distillation import eval_e3, report_e3
from ml.eval import e3_rollout
from ml.eval.e3_rollout import LOT_SIZES, MODELS, MODES, POLICY_SEEDS, UPDATE
from sim2d.params import load_vehicle_params
from sim2d.scenario import sample_scenario
from sim2d.sim import run_episode
from tools.dod import check_ccr06_prereg


def episode(n, seed, *, success=True, violation=False, contact=None, time=10.0, active=10, veto=0):
    return dict(n_agents=n, seed=seed, physical_success=success, admissibility_violation=violation,
                deadlock=False, timeout=False, first_contact=contact, finish_time=time if success else None,
                active_ticks=active, veto_ticks=veto)


@pytest.fixture
def protocol():
    provenance, lots = check_ccr06_prereg(require_empty=False)
    experts = {lot: [episode(*scenario_id) for scenario_id in ids] for lot, ids in lots.items()}
    hashes = {(model, seed): f"{i:064x}" for i, (model, seed) in enumerate(product(MODELS, POLICY_SEEDS), 1)}
    blocks, ccr05, c3 = [], {}, {}
    for model, seed, mode, lot in product(MODELS, POLICY_SEEDS, MODES, lots):
        rows = [episode(*scenario_id) for scenario_id in lots[lot]]
        blocks.append(dict(model=model, policy_seed=seed, mode=mode, n_agents=lot[1], split=lot[0],
                           update=UPDATE, checkpoint_sha256=hashes[model, seed], episodes=rows,
                           metrics=report_e3.block_metrics(rows, experts[lot], mode)))
        if model == "BC" and mode == "passthrough":
            ccr05[lot, seed] = deepcopy(rows)
        if model == "BC" and lot[1] in (5, 10):
            c3[lot, seed, mode] = deepcopy(rows)
    inputs = dict(expected_provenance=provenance, lots=lots, checkpoint_hashes=hashes,
                  experts=experts, ccr05=ccr05, c3=c3)
    return provenance, blocks, inputs


def test_official_runner_uses_ordered_loader_ids_without_selection(protocol, monkeypatch, tmp_path):
    provenance, _, inputs = protocol
    lots = inputs["lots"]
    calls = []

    def loader(*, require_empty, run=None, evaluations=None):
        assert require_empty is False
        if evaluations is not None:
            assert run == provenance
            assert len(evaluations) == 150
        return provenance, lots

    class Executor:
        def __init__(self, *, max_workers, mp_context, initializer, initargs):
            assert max_workers == 2 and mp_context.get_start_method() == "spawn"
            assert initializer is e3_rollout.init_worker

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def map(self, replay, scenario_ids, models, seeds, modes, *, chunksize):
            assert replay is e3_rollout._replay
            calls.append((scenario_ids, next(models), next(seeds), next(modes)))
            return (episode(*scenario_id) for scenario_id in scenario_ids)

    monkeypatch.setattr(eval_e3, "_require_clean_branch", lambda: None)
    monkeypatch.setattr(eval_e3, "check_ccr06_prereg", loader)
    monkeypatch.setattr(eval_e3, "load_norm", lambda _: {})
    monkeypatch.setattr(eval_e3, "load_privileged_norm", lambda *_: {"provenance": provenance})
    monkeypatch.setattr(eval_e3, "_load_checkpoints", lambda *_: {
        key: SimpleNamespace(sha256=digest) for key, digest in inputs["checkpoint_hashes"].items()
    })
    monkeypatch.setattr(eval_e3, "_load_references", lambda *_: (inputs["experts"], inputs["ccr05"], inputs["c3"]))
    monkeypatch.setattr(eval_e3, "ProcessPoolExecutor", Executor)
    monkeypatch.setattr(eval_e3, "OUTPUT", tmp_path / "e3")

    summary = json.loads(eval_e3.run_official(workers=2).read_text())
    for (ids, actual_model, actual_seed, actual_mode), (model, seed, mode, lot) in zip(
        calls, product(MODELS, POLICY_SEEDS, MODES, lots), strict=True,
    ):
        assert ids is lots[lot]
        assert (actual_model, actual_seed, actual_mode) == (model, seed, mode)
    assert sum(len(block["episodes"]) for block in summary["evaluations"]) == 9000
    assert summary["provenance"] == provenance
    assert summary["bc_parity"] == dict(ccr05_matched=900, c3_02_matched=1300, mismatches=0)
    assert "Prof. dr. Radu Tudor Ionescu" in (tmp_path / "e3/report.md").read_text()


def test_rejects_missing_reordered_or_substituted_scenarios(protocol):
    provenance, blocks, _ = protocol
    original = blocks[0]
    rows = original["episodes"]
    for altered in (rows[1:], [rows[1], rows[0], *rows[2:]],
                    [{**rows[0], "seed": -1}, *rows[1:]]):
        invalid = [{**original, "episodes": altered}, *blocks[1:]]
        with pytest.raises(ValueError, match="Identificatorii evaluați"):
            check_ccr06_prereg(require_empty=False, run=provenance, evaluations=invalid)


def test_rejects_wrong_provenance_checkpoint_mode_or_missing_cell(protocol):
    provenance, blocks, inputs = protocol
    with pytest.raises(ValueError, match="provenance"):
        report_e3.make_summary({**provenance, "norm_sha256": "wrong"}, blocks, **inputs)
    with pytest.raises(ValueError, match="checkpoint metadata"):
        report_e3.make_summary(provenance, [{**blocks[0], "checkpoint_sha256": "wrong"}, *blocks[1:]], **inputs)
    for invalid in ([{**blocks[0], "mode": "aegis_z1"}, *blocks[1:]], blocks[1:], [*blocks, blocks[0]]):
        with pytest.raises(ValueError, match="evaluation cell"):
            report_e3.make_summary(provenance, invalid, **inputs)


def test_rejects_single_episode_bc_parity_mismatch(protocol):
    provenance, blocks, inputs = protocol
    block = blocks[0]
    block["episodes"][0]["admissibility_violation"] = True
    block["metrics"] = report_e3.block_metrics(block["episodes"], inputs["experts"]["rollout_eval", 2],
                                               block["mode"])
    with pytest.raises(ValueError, match="BC parity mismatch.*CCR-05"):
        report_e3.make_summary(provenance, blocks, **inputs)

    block = next(b for b in blocks if report_e3.block_key(b) == ("BC", 0, "aegis_z1_follow", ("rollout_eval", 5)))
    block["episodes"][0]["active_ticks"] += 1
    with pytest.raises(ValueError, match="BC parity mismatch.*C3-02.*active_ticks"):
        report_e3.verify_bc_block(block, inputs["ccr05"], inputs["c3"])


def test_metrics_keep_inadmissible_episodes_and_classify_first_contact():
    contacts = (None, None, "robot_robot", "wall", "simultaneous")
    rows = [episode(5, i, success=i < 2, violation=i in (0, 4), contact=contact)
            for i, contact in enumerate(contacts)]
    rows[2]["deadlock"] = True
    rows[3]["timeout"] = True
    stats = report_e3.block_metrics(rows, [episode(5, i) for i in range(len(rows))], "passthrough")
    assert stats["episodes"] == 5
    assert stats["physical_success"] == stats["admissibility_violation"] == 2 / 5
    assert stats["success_and_admissible"] == stats["deadlock"] == stats["timeout"] == 1 / 5
    assert stats["first_contact"] == dict(wall=1 / 5, robot_robot=1 / 5, simultaneous=1 / 5)


def test_time_requires_success_pair_and_veto_counts_active_agent_ticks(monkeypatch):
    rows = [episode(2, 0, time=20.0, violation=True, active=10, veto=2),
            episode(2, 1, active=30),
            episode(2, 2, success=False, active=60, veto=3)]
    references = [episode(2, 0), episode(2, 1, success=False), episode(2, 2)]
    stats = report_e3.block_metrics(rows, references, "aegis_z1_follow")
    assert (stats["eligible_pairs"], stats["normalized_time"]) == (1, 2.0)
    assert (stats["active_ticks"], stats["veto_ticks"]) == (100, 5)
    assert stats["veto_tick_rate"] == 5 / 100
    assert stats["veto_episode_rate"] == 2 / 3
    assert report_e3.block_metrics(rows[1:], references[1:], "aegis_z1_follow")["normalized_time"] is None

    scenario_id = (2, 9000000)
    scenario = sample_scenario(scenario_id[1], scenario_id[0])
    delays = {agent.agent_id: agent.start_delay for agent in scenario.agents}
    dt = load_vehicle_params().dt

    def stop(*_):
        return 0.0, 0.0

    result = run_episode(scenario, policy_fn=stop)
    expected_ticks = sum(frame.tick * dt >= delays[step.agent_id]
                         for frame in result.ticks for step in frame.agents)
    monkeypatch.setattr(e3_rollout, "_load_policy", lambda *_: stop)
    row = e3_rollout._replay(scenario_id, "BC", 0, "passthrough")
    assert row["active_ticks"] == expected_ticks
    assert row["veto_ticks"] == 0


def _set_successes(block, count, experts):
    for i, row in enumerate(block["episodes"]):
        row.update(physical_success=i < count, finish_time=10.0 if i < count else None)
    lot = block["split"], block["n_agents"]
    block["metrics"] = report_e3.block_metrics(block["episodes"], experts[lot], block["mode"])


def test_rq2_uses_only_paired_n5_passthrough_students(protocol):
    _, blocks, inputs = protocol
    index = {report_e3.block_key(block): block for block in blocks}
    lot = "rollout_eval", 5
    for model, seed, mode, cell_lot in index:
        if model != "BC":
            count = 0 if model == "S←1a" else LOT_SIZES[cell_lot]
            _set_successes(index[model, seed, mode, cell_lot], count, inputs["experts"])
    delta_counts = (4, -2, 7, 0, 1)
    for seed, count in enumerate(delta_counts):
        _set_successes(index["S←1a", seed, "passthrough", lot], 25 + count, inputs["experts"])
        _set_successes(index["S←1b", seed, "passthrough", lot], 25, inputs["experts"])
    primary = report_e3.primary_contrast(index)
    delta = 2 * np.asarray(delta_counts)
    draws = np.random.default_rng(0).integers(0, 5, size=(10000, 5))
    assert primary["by_seed_order"] == list(range(5))
    np.testing.assert_array_equal(primary["by_seed_pp"], delta)
    np.testing.assert_allclose(primary["mean_pp"], delta.mean())
    np.testing.assert_allclose(primary["ci95_pp"], np.percentile(delta[draws].mean(axis=1), [2.5, 97.5]))
    assert (primary["rq"], primary["n_agents"], primary["mode"], primary["update"]) == (
        "RQ2", 5, "passthrough", 3603,
    )


def test_negative_and_inconclusive_rq2_pass_but_invalid_audit_fails(protocol):
    provenance, blocks, inputs = protocol
    students = [b for b in blocks if b["model"] == "S←1a" and
                (b["mode"], b["split"], b["n_agents"]) == ("passthrough", "rollout_eval", 5)]
    for count, verdict in ((40, "dezavantaj"), (50, "neconcludent")):
        for block in students:
            _set_successes(block, count, inputs["experts"])
        summary = report_e3.make_summary(provenance, blocks, **inputs)
        assert summary["primary_contrast"]["verdict"] == verdict
    students[0]["metrics"]["physical_success"] = 0
    with pytest.raises(ValueError, match="Episode metrics differ"):
        report_e3.make_summary(provenance, blocks, **inputs)
