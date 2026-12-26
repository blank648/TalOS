"""Exercise the frozen matrix, paired summaries and E1-topo rollout adapter."""

import pytest
import torch

from experiments.e1_topo.report_e1_topo import POOL, contrasts
from experiments.e1_topo.run_e1_topo import frozen_scenarios, matrix_keys, pooled_metrics
from ml.eval.e1_topo_rollout import evaluate_scenario
from ml.models.policy import PolicyNet, RawObsPolicy
from sim2d.scenario import sample_scenario as sample_world1
from sim2d.topo_scenarios import sample_scenario as sample_topology
from tools.dod import CCR08_EVAL_CELLS, _ccr08_contrasts, _ccr08_frozen_lots


def test_frozen_inventory_and_matrix():
    lots = _ccr08_frozen_lots()
    scenarios = frozen_scenarios(lots)
    assert tuple(sorted(scenarios)) == tuple(sorted(CCR08_EVAL_CELLS))
    assert all([scenario.episode_seed for scenario in scenarios[key]] == lots[key] for key in lots)
    keys = matrix_keys(3624, 10872)
    assert len(set(keys)) == len(keys) == 390
    assert sum(len(scenarios[key[:2]]) for key in keys) == 20_400
    assert {key[2] for key in keys if key[1] == 10} == {10872}
    topology, n = "topo_5way", 5
    reordered = {**lots, (topology, n): list(reversed(lots[topology, n]))}
    with pytest.raises(ValueError, match="ordered benchmark IDs"):
        frozen_scenarios(reordered)


def test_pooled_metrics_retain_admission_violations_and_pair_times():
    key = "topo_4way", 2
    experts = {key: [dict(seed=2, physical_success=True, finish_time=8.0),
                     dict(seed=1, physical_success=True, finish_time=10.0)]}
    blocks = []
    for seed in range(5):
        rows = [dict(seed=2, physical_success=seed == 4, admissibility_violation=True, active_ticks=200,
                     veto_ticks=seed, deadlock=seed != 4, timeout=False, first_contact=None,
                     finish_time=10.0 if seed == 4 else None),
                dict(seed=1, physical_success=False, admissibility_violation=False, active_ticks=300,
                     veto_ticks=0, deadlock=False, timeout=False, first_contact="simultaneous", finish_time=None)]
        blocks.append(dict(topology=key[0], n_agents=key[1], update=12, mode="aegis_z1_follow", regime="Curriculum",
                           policy_seed=seed, episodes=rows))
    metrics = pooled_metrics(blocks, experts)[0]["metrics"]
    assert metrics["episodes"] == 10
    assert metrics["physical_success"] == 0.1
    assert metrics["admissibility_violation"] == 0.5
    assert metrics["success_and_admissible"] == 0.0
    assert metrics["first_contact"] == {"wall": 0.0, "robot_robot": 0.0, "simultaneous": 0.5}
    assert metrics["active_ticks"] == 2500
    assert metrics["veto_tick_rate"] == 10 / 2500
    assert metrics["veto_episode_rate"] == 0.4
    assert metrics["eligible_pairs"] == 1
    assert metrics["normalized_time"] == 1.25
    blocks[4]["episodes"][0].update(physical_success=False, finish_time=None)
    assert pooled_metrics(blocks, experts)[0]["metrics"]["normalized_time"] is None
    blocks[4]["episodes"].reverse()
    with pytest.raises(ValueError, match="scenario order"):
        pooled_metrics(blocks, experts)


def test_primary_contrasts_and_joint_rule():
    length, updates = 12, 36
    blocks = {}
    for topology, n, update, mode, regime, seed in matrix_keys(length, updates):
        success = regime == "Curriculum" or (regime == "Uniform" and update == updates)
        blocks[topology, n, update, mode, regime, seed] = [dict(seed=i, physical_success=success) for i in range(3)]
    rows, findings = contrasts(blocks, length, updates)
    _ccr08_contrasts(dict(contrasts=rows, rq1_topo=findings), blocks, length, updates)
    assert len(rows) == 68 and sum(row["primary"] for row in rows) == 8
    assert findings == dict(joint_positive=False, by_update={"12": True, "36": False})
    row, = [r for r in rows if r["primary"] and r["topology"] == POOL and r["comparison"] == "Uniform"
            and r["update"] == updates]
    assert row["by_seed_pp"] == [0] * 5 and row["verdict"] == "Inconclusive"
    blocks["topo_5way", 5, updates, "passthrough", "Anti", 4][0]["seed"] = 100
    with pytest.raises(ValueError, match="Unmatched scenarios"):
        contrasts(blocks, length, updates)


def test_rollouts_use_eval_and_no_grad_with_a_same_episode_snapshot():
    with torch.random.fork_rng(devices=[]):
        model = PolicyNet()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.layers[-1].bias[0] = -50.0
    norm = dict(mean=[0.0] * 56, std=[1.0] * 56, v_max=0.5, delta_max=0.4614)
    policy = RawObsPolicy(model, norm, (3,)).eval()

    def verify_mode(module, _args):
        assert not module.training and not torch.is_grad_enabled()

    policy.register_forward_pre_hook(verify_mode)
    four = evaluate_scenario(sample_world1(101, 2), "passthrough", policy)
    five = evaluate_scenario(sample_topology("topo_5way", 102, 2), "aegis_z1_follow", policy)
    assert four["deadline_s"] == 48 and four["deadlock"] and four["veto_ticks"] == 0
    assert five["deadline_s"] == 60 and five["deadlock"]
    assert five["short_deadline"]["deadline_s"] == 48 and five["short_deadline"]["deadlock"]
    assert four["active_ticks"] > 0 and five["active_ticks"] > 0
    with pytest.raises(ValueError, match="eval mode"):
        evaluate_scenario(sample_world1(101, 2), "passthrough", policy.train())
