"""Verify the frozen E2-topo replay protocol and tick-level outcomes."""

from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from multiprocessing import get_context

import pytest
import torch

from experiments.e2_topo import run_e2_topo as runner
from ml.eval import topo_rollout
from ml.eval.topo_rollout import Checkpoint, EXPERT, PASSTHROUGH, SHIELDED, episode_metrics, evaluate_scenario
from ml.models.policy import normalize_obs
from sim2d.sim import AdmissionFailure
from sim2d.topo_scenarios import TopologyAgent, TopologyScenario, sample_scenario
from sim2d.topo_sim import TopologySimulation
from sim2d.vehicle import Command, Vehicle
from tools.dod import (
    CCR07_BENCHMARK, CCR07_CELLS, CCR07_FILE_LOCKS, CCR07_MODES, CCR07_REGIMES, REPO,
    _ccr07_check_evaluation_order, _ccr07_ordered_lots, audit_ccr07_metrics,
)


@pytest.fixture(scope="module")
def benchmark():
    data = (REPO / CCR07_BENCHMARK).read_bytes()
    return _ccr07_ordered_lots(data), json.loads(data)


def test_e0_gate_and_execution_provenance_required_before_output(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "_require_clean_head", lambda execution: None)
    monkeypatch.setattr(runner, "CCR07_RUN", str(tmp_path / "evaluations.json"))
    calls = []

    def reject_gate(summary):
        assert summary["max_attempts"] == 128
        calls.append("gate")
        raise AssertionError("E0 gate failed")

    def reject_provenance(*, require_empty):
        calls.append("provenance")
        assert require_empty is False
        raise ValueError("Frozen-input provenance failed")

    monkeypatch.setattr(runner, "audit_ccr07_e0", reject_gate)
    monkeypatch.setattr(runner, "check_ccr07_prereg", reject_provenance)
    with pytest.raises(AssertionError, match="E0 gate failed"):
        runner.run_official(2)
    assert calls == ["gate"]
    monkeypatch.setattr(runner, "audit_ccr07_e0", lambda summary: calls.append("gate passed"))
    with pytest.raises(ValueError, match="Frozen-input provenance failed"):
        runner.run_official(2)
    assert calls == ["gate", "gate passed", "provenance"]
    assert not list(tmp_path.iterdir())


def test_ordered_common_lots_without_policy_readmission(benchmark):
    ids, data = benchmark
    lots, references = runner._frozen_lots(ids, data)
    used = []

    class FrozenReplay:
        def imap(self, replay, jobs, *, chunksize):
            assert replay is runner._replay and chunksize > 0
            for scenario, mode, checkpoint in jobs:
                used.append((scenario, mode, checkpoint))
                key = scenario.topology, len(scenario.agents)
                expected = next(row for row in references[key] if row["seed"] == scenario.episode_seed)
                yield dict(expected, admissibility_violation=mode != EXPERT, active_ticks=11, veto_ticks=0)

    checkpoints = runner._checkpoint_inventory()
    blocks = runner._evaluate(FrozenReplay(), lots, references, checkpoints)
    assert len(used) == 6200
    assert all(checkpoint is None and mode == EXPERT for _, mode, checkpoint in used[:200])
    assert all(checkpoint is not None and mode in CCR07_MODES for _, mode, checkpoint in used[200:])
    assert [scenario for scenario, _, _ in used[:200]] == [scenario for group in lots.values() for scenario in group]
    _ccr07_check_evaluation_order(blocks, ids, {key: checkpoint.sha256 for key, checkpoint in checkpoints.items()})
    audit_ccr07_metrics(blocks)
    assert all(block["metrics"]["admissibility_violation"] == 1 for block in blocks if block["mode"] != EXPERT)


def test_rejects_duplicate_missing_reordered_substituted_or_wrong_checkpoint_cells(benchmark):
    lots, _ = benchmark
    hashes = {key: checkpoint.sha256 for key, checkpoint in runner._checkpoint_inventory().items()}
    blocks = []
    for (topology, n_agents), regime, seed, mode in product(CCR07_CELLS, CCR07_REGIMES, range(5), CCR07_MODES):
        blocks.append(dict(
            topology=topology, n_agents=n_agents, regime=regime, policy_seed=seed, mode=mode,
            checkpoint_sha256=hashes[regime, seed], update=3603, masked_obs_indices=[3],
            obs_transform_version="zscore-mask-v1", norm_sha256=CCR07_FILE_LOCKS[runner.D2_NORM],
            eval_mode=True, training_updates=0, dart_noise=0, readmission_attempts=0,
            episodes=[dict(topology=topology, n_agents=n_agents, seed=value) for value in lots[topology, n_agents]],
        ))
    for topology, n_agents in CCR07_CELLS:
        blocks.append(dict(topology=topology, n_agents=n_agents, regime=EXPERT, policy_seed=None, mode=EXPERT,
                           episodes=[dict(topology=topology, n_agents=n_agents, seed=value)
                                     for value in lots[topology, n_agents]]))
    _ccr07_check_evaluation_order(blocks, lots, hashes)
    reordered, substituted, wrong_checkpoint, readmitted = [deepcopy(blocks[0]) for _ in range(4)]
    reordered["episodes"][:2] = reordered["episodes"][:2][::-1]
    substituted["episodes"][0]["seed"] = -1
    wrong_checkpoint["checkpoint_sha256"] = hashes["Anti", 4]
    readmitted["readmission_attempts"] = 1
    for invalid in (blocks + blocks[:1], blocks[:-1], *([block, *blocks[1:]]
                    for block in (reordered, substituted, wrong_checkpoint, readmitted))):
        with pytest.raises(ValueError):
            _ccr07_check_evaluation_order(invalid, lots, hashes)


def test_policy_violations_remain_in_denominator_and_tick_accounting_is_exact(monkeypatch):
    scenario = TopologyScenario("topo_3way", 41, (
        TopologyAgent(0, "E", "W", 0.1, 0.02), TopologyAgent(1, "S", "E", 0.1, 0.04),
    ), 0.0, "NE")
    monkeypatch.setattr(topo_rollout, "primary_deadline", lambda topology, n: 0.08)
    monkeypatch.setattr(topo_rollout, "diagnostic_deadline", lambda topology, n: 0.10)
    monkeypatch.setattr(topo_rollout, "check_admission", lambda tick, *_: AdmissionFailure(tick, 0, False, ()))
    calls = []

    def veto_every_other_tick(command, *_args, **_kwargs):
        calls.append(command)
        if len(calls) % 2:
            return Command(0.0, command.delta), True
        return command, False

    monkeypatch.setattr(topo_rollout, "shield_command", veto_every_other_tick)
    policy = lambda obs: obs.new_tensor([0.1, 0.0])
    shielded = evaluate_scenario(scenario, SHIELDED, policy)
    passthrough = evaluate_scenario(scenario, PASSTHROUGH, policy)
    assert shielded["admissibility_violation"] and passthrough["admissibility_violation"]
    assert shielded["admission_failure"]["tick"] == 0
    assert shielded["timeout"] and shielded["continuation"]["timeout"]
    assert (shielded["active_ticks"], shielded["veto_ticks"], len(calls)) == (5, 3, 7)
    assert (passthrough["active_ticks"], passthrough["veto_ticks"]) == (5, 0)

    succeeded = dict(shielded, physical_success=True, timeout=False, finish_time=8)
    other_seed = dict(passthrough, seed=42, admissibility_violation=False)
    expert = dict(succeeded, finish_time=4, admissibility_violation=False)
    metrics = episode_metrics([succeeded, other_seed], [expert, dict(expert, seed=42)])
    assert metrics["physical_success"] == metrics["admissibility_violation"] == 0.5
    assert metrics["success_and_admissible"] == 0
    assert metrics["veto_tick_rate"] == 3 / 10 and metrics["veto_episode_rate"] == 0.5
    assert metrics["eligible_pairs"] == 1 and metrics["normalized_time"] == 2
    assert episode_metrics([shielded], [expert])["normalized_time"] is None


def test_frozen_eval_mode_zero_training_and_zero_dart_noise(monkeypatch, tmp_path):
    checkpoint = runner._checkpoint_inventory()["Curriculum", 0]
    norm_path = REPO / runner.D2_NORM
    norm_hash = CCR07_FILE_LOCKS[runner.D2_NORM]
    policy = topo_rollout.load_frozen_policy(checkpoint, norm_path, norm_hash)
    assert all(not module.training for module in policy.modules())
    assert all(not parameter.requires_grad and parameter.dtype == torch.float32 and parameter.device.type == "cpu"
               for parameter in policy.parameters())
    before = {name: tensor.clone() for name, tensor in policy.state_dict().items()}
    observed = []
    hook = policy.model.register_forward_pre_hook(lambda module, args: observed.append(args[0].clone()))
    scenario = sample_scenario("topo_3way", 42, 2)
    evaluate_scenario(scenario, PASSTHROUGH, policy)
    hook.remove()

    original_observations = []
    policy_commands, applied_commands = [], []

    def capture(obs):
        assert torch.is_inference_mode_enabled()
        original_observations.append(obs.clone())
        action = policy(obs)
        policy_commands.append(Command(*action.tolist()))
        return action

    original_step = Vehicle.step

    def capture_step(vehicle, speed, steering):
        if (speed, steering) != (0.0, 0.0):
            applied_commands.append(Command(speed, steering))
        return original_step(vehicle, speed, steering)

    monkeypatch.setattr(Vehicle, "step", capture_step)
    result = evaluate_scenario(scenario, PASSTHROUGH, capture)
    assert applied_commands == policy_commands
    assert len(applied_commands) == result["active_ticks"] and result["veto_ticks"] == 0
    assert len(original_observations) == len(observed) > 0
    for raw, actual in zip(original_observations, observed, strict=True):
        expected = normalize_obs(raw, policy.norm)
        expected[3] = 0
        assert torch.equal(actual, expected)
    assert all(torch.equal(tensor, before[name]) for name, tensor in policy.state_dict().items())
    assert sha256(checkpoint.path.read_bytes()).hexdigest() == checkpoint.sha256

    tampered = tmp_path / "bad.pt"
    tampered.write_bytes(b"corrupted checkpoint")
    monkeypatch.setattr(torch, "load", lambda *_args, **_kwargs: pytest.fail("Loaded an unverified checkpoint"))
    with pytest.raises(ValueError, match="Checkpoint SHA-256 mismatch"):
        topo_rollout.load_frozen_policy(Checkpoint("Curriculum", 0, tampered, checkpoint.sha256), norm_path, norm_hash)


def test_deterministic_replay_in_both_modes():
    checkpoint = runner._checkpoint_inventory()["Uniform", 2]
    scenarios = [sample_scenario("topo_3way", 25, 2), sample_scenario("topo_5way", 26, 2)]
    jobs = [(scenario, mode, checkpoint) for scenario, mode in product(scenarios, CCR07_MODES)]
    with get_context("spawn").Pool(2, initializer=runner._init_worker) as pool:
        first = pool.map(runner._replay, jobs, chunksize=1)
        second = pool.map(runner._replay, jobs[::-1], chunksize=1)[::-1]
    assert first == second
    assert all(row["active_ticks"] > 0 for row in first)
    assert all(row["veto_ticks"] == 0 for row, (_, mode, _) in zip(first, jobs, strict=True) if mode == PASSTHROUGH)
    assert all("short_deadline" in row for row in first if row["topology"] == "topo_5way")

    for scenario in scenarios:
        expected = TopologySimulation(scenario).run(diagnose=True).primary
        actual = evaluate_scenario(scenario, EXPERT)
        for field in ("physical_success", "collision", "deadlock", "timeout", "finish_time", "first_contact"):
            assert actual[field] == getattr(expected, field)
