"""Verify E1-topo scheduling, checkpoint coverage and the raw ONNX interface."""

import numpy as np
import pytest
import torch
import yaml

from experiments.e1_topo.plan_e1_topo import BATCH_SIZE, cell_indices, compute_budget, make_triplet
from experiments.e1_topo.train_e1_topo import CONFIG, checkpoint_updates, onnx_parity
from ml.models.policy import PolicyNet, RawObsPolicy
from tools.dod import CCR08_CELLS, CCR08_QUOTAS, CCR08_TOPOLOGIES, _ccr08_batch_digests


def test_global_indices_follow_shard_and_inventory_order(tmp_path):
    first, second = "shard_000.npz", "shard_001.npz"
    np.savez(tmp_path / first, ep_id=np.array([9, 8, 1, 8], dtype=np.int32))
    np.savez(tmp_path / second, ep_id=np.array([1, 9], dtype=np.int32))
    inventory = {1: {"topology": "topo_4way", "N": 5}, 9: {"topology": "topo_3way", "N": 1},
                 8: {"topology": "topo_4way", "N": 5}}
    cells = cell_indices(tmp_path, inventory, [first, second])
    np.testing.assert_array_equal(cells["topo_4way", 5], [1, 2, 3, 4])
    np.testing.assert_array_equal(cells["topo_3way", 1], [0, 5])
    assert cells["topo_5way", 5].shape == (0,)


@pytest.fixture
def synthetic_cells():
    return {
        (topology, n): np.arange(i * 5000, i * 5000 + BATCH_SIZE * (n + i % 3) + i, dtype=np.int64)
        for i, (topology, n) in enumerate(CCR08_CELLS)
    }


def test_budget_uses_each_fleet_sizes_limiting_topology(synthetic_cells):
    budget = compute_budget(synthetic_cells)
    assert budget["m_N"] == {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
    assert (budget["K"], budget["L"], budget["U"]) == (15, 45, 135)
    for row in budget["cells"]:
        assert row["retained"] - row["omitted"] == BATCH_SIZE * row["N"]
    synthetic_cells["topo_5way", 2] = np.arange(BATCH_SIZE - 1)
    with pytest.raises(ValueError, match="G7"):
        compute_budget(synthetic_cells)


def test_triplet_has_matched_frames_batches_and_phase_two(synthetic_cells):
    budget = compute_budget(synthetic_cells)
    k, length, updates = (budget[key] for key in ("K", "L", "U"))
    triplet = make_triplet(synthetic_cells, budget, 2)
    curriculum = triplet["Curriculum"]
    expected_anti = np.concatenate((curriculum[2 * k:length], curriculum[k:2 * k], curriculum[:k]))
    np.testing.assert_array_equal(triplet["Anti"][:length], expected_anti)
    for topology, block in zip(CCR08_TOPOLOGIES, np.split(curriculum[:length], 3), strict=True):
        assert len(np.unique(block)) == k * BATCH_SIZE
        for n in CCR08_QUOTAS:
            assert np.isin(block, synthetic_cells[topology, n]).sum() == BATCH_SIZE * budget["m_N"][str(n)]

    digests = []
    _, appearances = np.unique(curriculum, return_counts=True)
    assert np.all(appearances == 3)
    for plan in triplet.values():
        assert plan.shape == (updates, BATCH_SIZE) and plan.dtype == np.int64
        np.testing.assert_array_equal(plan[length:], curriculum[length:])
        np.testing.assert_array_equal(plan[length:2 * length], plan[2 * length:])
        digests.append(_ccr08_batch_digests(plan, length))
    assert len({row["batch_sequence_hash"] for row in digests}) == 3
    assert len({row["batch_multiset_hash"] for row in digests}) == 1
    assert len({row["phase2_sequence_hash"] for row in digests}) == 1
    np.testing.assert_array_equal(make_triplet(synthetic_cells, budget, 2)["Uniform"], triplet["Uniform"])
    assert not np.array_equal(make_triplet(synthetic_cells, budget, 3)["Uniform"], triplet["Uniform"])


def test_training_config_and_checkpoint_schedule():
    assert yaml.safe_load(CONFIG.read_bytes()) == dict(
        model="PolicyNet", device="cpu", dtype="float32", torch_threads=1, deterministic=True,
        batch_size=256, loss="MSE", optimizer="AdamW", learning_rate=1e-3, weight_decay=1e-4,
        lr_schedule=None, early_stopping=False, continuous_optimizer=True, masked_obs_indices=[3],
        obs_transform_version="zscore-mask-v1",
    )
    assert checkpoint_updates(3624, 10872) == {
        1087, 2174, 3262, 3624, 4349, 5436, 6523, 7610, 8698, 9785, 10872,
    }
    assert len(checkpoint_updates(30, 100)) == 10


def test_raw_onnx_parity_and_mask(tmp_path):
    norm = dict(mean=[0.1] * 56, std=[0.9] * 56, v_max=0.50, delta_max=0.4614)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        policy = RawObsPolicy(PolicyNet(), norm, (3,)).eval()
    path = tmp_path / "policy.onnx"
    policy.export_onnx(path)
    observations = np.random.default_rng(42).standard_normal((12, 56)).astype(np.float32)
    parity = onnx_parity(path, policy, observations)
    assert parity["max_abs_err_batch1"] <= 1e-5
    assert parity["max_abs_err_dynamic"] <= 1e-5
    assert parity["obs0_max_change_batch1"] > 1e-5
    assert parity["obs0_max_change_dynamic"] > 1e-5
    assert set(tmp_path.iterdir()) == {path}
