"""Verify the E1-v2 raw-input and optimizer audit contracts."""

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from ml import train_bc as bc
from ml.curriculum.batches import build_batch_plans
from ml.models.policy import PolicyNet, RawObsPolicy, load_norm


D2 = Path(__file__).resolve().parents[2] / "data/d2"


@pytest.fixture
def train_dataset(tmp_path):
    root = tmp_path / "dataset"
    train = root / "train"
    train.mkdir(parents=True)
    (root / "norm.json").write_bytes((D2 / "norm.json").read_bytes())
    counts = [515, 520, 777]
    episodes = [dict(ep_id=i, C=i, split="train", n_frames=count) for i, count in enumerate(counts)]
    (root / "episodes.jsonl").write_text(
        "".join(json.dumps(episode) + "\n" for episode in episodes), encoding="utf-8",
    )
    norm = load_norm(root / "norm.json")
    rows = np.arange(sum(counts), dtype=np.float32)
    obs = np.random.default_rng(42).normal(norm["mean"], norm["std"], (len(rows), 56)).astype(np.float32)
    obs[:, 0] = norm["mean"][0] + norm["std"][0] * rows / 2048
    actions = np.column_stack((norm["v_max"] * rows / 2048, np.zeros_like(rows)))
    np.savez(train / "shard_000.npz", obs56=obs, act=actions, ep_id=np.repeat(np.arange(3), counts))
    return root


def test_checkpoint_and_onnx_apply_train_norm_then_mask_3(train_dataset, tmp_path, monkeypatch):
    models = []

    def capture_model():
        model = PolicyNet()
        models.append(model)
        return model

    monkeypatch.setattr(bc, "PolicyNet", capture_model)
    output = tmp_path / "run"
    summary = bc.train_bc(train_dataset, output, regime="Curriculum", seed=4, masked_obs_indices=[3])
    trained, = models
    norm = load_norm(D2 / "norm.json")
    in_memory = RawObsPolicy(trained.eval(), norm, [3]).eval()
    loaded = RawObsPolicy.from_checkpoint(output / summary["checkpoints"][-1]["path"])
    exported = tmp_path / "policy.onnx"
    loaded.export_onnx(exported)
    graph = onnx.load(exported)
    onnx.checker.check_model(graph)
    assert {item.domain: item.version for item in graph.opset_import}[""] == 17
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(exported), sess_options=options, providers=["CPUExecutionProvider"])

    with np.load(D2 / "train/shard_000.npz", allow_pickle=False) as shard:
        raw = torch.from_numpy(shard["obs56"][::137][:32].copy())
    masked_probe = raw.clone()
    masked_probe[:, 3] += 5.0
    active_probe = raw.clone()
    active_probe[:, 0] += 0.5
    probes = torch.cat((raw, masked_probe, active_probe))
    mean, std = map(probes.new_tensor, (norm["mean"], norm["std"]))
    expected_obs = (probes - mean) / torch.where(std == 0, 1.0, std)
    expected_obs[:, 3] = 0.0
    with torch.inference_mode():
        expected = (trained(expected_obs) * probes.new_tensor([norm["v_max"], norm["delta_max"]])).numpy()
        memory = in_memory(probes).numpy()
        checkpoint = loaded(probes).numpy()
    runtime = session.run(["actions"], {"obs56": probes.numpy()})[0]
    np.testing.assert_array_equal(memory, expected)
    errors = [float(np.max(np.abs(a - b))) for a, b in ((memory, checkpoint), (memory, runtime), (checkpoint, runtime))]
    assert max(errors) <= 1e-5
    print(f"Max absolute errors (memory/checkpoint, memory/ONNX, checkpoint/ONNX): {errors}")
    for output_values in (memory, checkpoint, runtime):
        baseline, masked, active = np.split(output_values, 3)
        np.testing.assert_array_equal(masked, baseline)
        assert np.max(np.abs(active - baseline)) > 1e-5


def test_consumption_log_matches_optimizer_inputs(train_dataset, tmp_path, monkeypatch):
    target_batches = []
    obs_batches = []
    consumed = []

    class ObservedPolicy(PolicyNet):
        def forward(self, obs):
            assert torch.all(obs[:, 3] == 0)
            obs_batches.append(torch.round(obs[:, 0] * 2048).long().numpy())
            return super().forward(obs)

    class ObservedLoss(torch.nn.MSELoss):
        def forward(self, output, targets):
            target_batches.append(torch.round(targets[:, 0] * 2048).long().numpy())
            return super().forward(output, targets)

    class ObservedOptimizer(torch.optim.AdamW):
        def step(self, closure=None):
            assert len(obs_batches) == len(target_batches) == len(consumed) + 1
            np.testing.assert_array_equal(obs_batches[-1], target_batches[-1])
            consumed.append(target_batches[-1])
            return super().step(closure)

    monkeypatch.setattr(bc, "PolicyNet", ObservedPolicy)
    monkeypatch.setattr(bc.nn, "MSELoss", ObservedLoss)
    monkeypatch.setattr(bc.torch.optim, "AdamW", ObservedOptimizer)
    output = tmp_path / "run"
    summary = bc.train_bc(
        train_dataset, output, regime="Anti", seed=3, masked_obs_indices=[3], record_audit=True,
    )
    logged = np.load(output / summary["consumed_indices"], allow_pickle=False)
    assert logged.shape == (summary["U"], 256) and np.issubdtype(logged.dtype, np.integer)
    np.testing.assert_array_equal(logged, np.stack(consumed))
    plan = build_batch_plans(train_dataset, batch_seed=3)["Anti"]
    np.testing.assert_array_equal(logged, plan.batches)
    assert {entry["update"] for entry in summary["checkpoints"]} == {
        plan.phase1_end_update, *plan.checkpoint_updates,
    }
