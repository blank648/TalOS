"""MODEL-1 architecture, reproducibility and training checks."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from ml import train_bc as bc
from ml.curriculum.batches import BATCH_SIZE, BatchPlan, build_batch_plans
from ml.models.policy import PolicyNet, denormalize_actions, load_norm, normalize_actions, normalize_obs


D0 = Path(__file__).resolve().parents[2] / "data" / "d0"
SEED = 42


def test_policy_architecture_and_outputs():
    model = PolicyNet()
    assert sum(param.numel() for param in model.parameters() if param.requires_grad) == 15_682
    layers = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in layers] == [(56, 128), (128, 64), (64, 2)]
    assert all(layer.bias is not None for layer in layers)
    assert sum(isinstance(layer, nn.ReLU) for layer in model.modules()) == 2

    with torch.no_grad():
        layers[-1].weight.zero_()
        layers[-1].bias.copy_(torch.tensor([1.0, -1.0]))
        expected = torch.stack((torch.tensor(1.0).sigmoid(), torch.tensor(-1.0).tanh()))
        torch.testing.assert_close(model(torch.zeros(56)), expected)
        torch.testing.assert_close(model(torch.zeros(3, 56)), expected.expand(3, 2))


def test_normalization():
    norm = load_norm(D0 / "norm.json")
    mean, std = torch.tensor(norm["mean"]), torch.tensor(norm["std"])
    torch.testing.assert_close(normalize_obs(mean + 2 * std, norm), torch.full((56,), 2.0))
    norm["std"][0] = 0.0
    normalized = normalize_obs(torch.stack((mean, mean + 1)), norm)
    assert torch.isfinite(normalized).all()
    assert normalized[:, 0].tolist() == pytest.approx([0.0, 1.0])

    actions = torch.tensor([[norm["v_max"], -norm["delta_max"]], [0.0, norm["delta_max"]]])
    targets = normalize_actions(actions, norm)
    torch.testing.assert_close(targets, torch.tensor([[1.0, -1.0], [0.0, 1.0]]))
    torch.testing.assert_close(denormalize_actions(targets, norm), actions)


@pytest.fixture
def small_dataset(tmp_path):
    root = tmp_path / "dataset"
    train = root / "train"
    train.mkdir(parents=True)
    norm = load_norm(D0 / "norm.json")
    (root / "norm.json").write_text(json.dumps(norm), encoding="utf-8")
    counts = [610, 560, 570, 590]
    episodes = [dict(ep_id=i, split="train", C=i / 4, n_frames=count) for i, count in enumerate(counts)]
    (root / "episodes.jsonl").write_text(
        "".join(f"{json.dumps(episode)}\n" for episode in episodes), encoding="utf-8"
    )
    ep_ids = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    rng = np.random.default_rng(0)
    obs56 = rng.normal(norm["mean"], norm["std"], (len(ep_ids), 56)).astype(np.float32)
    actions = rng.uniform([0, -norm["delta_max"]], [norm["v_max"], norm["delta_max"]],
                          (len(ep_ids), 2)).astype(np.float32)
    for i, rows in enumerate((slice(0, 1234), slice(1234, None))):
        np.savez(train / f"shard_{i:03d}.npz", obs56=obs56[rows], act=actions[rows], ep_id=ep_ids[rows])
    return root


def _weight_bytes(state_dict):
    return {name: value.detach().numpy().tobytes() for name, value in state_dict.items()}


def test_bc_reproducibility_and_artifacts(small_dataset, tmp_path, monkeypatch):
    plans = build_batch_plans(small_dataset, batch_seed=SEED)
    norm = load_norm(small_dataset / "norm.json")
    initial = []

    def capture_initial_weights():
        model = PolicyNet()
        initial.append(_weight_bytes(model.state_dict()))
        return model

    monkeypatch.setattr(bc, "PolicyNet", capture_initial_weights)
    outputs = []
    final = []
    for i, regime in enumerate(("Uniform", "Uniform", "Curriculum", "Anti")):
        run_dir = tmp_path / f"run_{i}"
        if i == 0:
            run_dir.mkdir()
        summary = bc.train_bc(small_dataset, run_dir, regime=regime, seed=SEED)
        outputs.append(run_dir)

        plan = plans[regime]
        assert summary == json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["regime"] == regime
        assert summary["seed"] == SEED
        assert summary["U"] == plan.total_updates == len(summary["loss"])
        assert summary["phase1_end_update"] == plan.phase1_end_update
        assert summary["dropped_frames"] == plan.dropped_frames
        assert summary["batch_multiset_hash"] == plan.batch_multiset_hash
        assert summary["batch_sequence_hash"] == plan.batch_sequence_hash

        checkpoints = summary["checkpoints"]
        assert tuple(entry["update"] for entry in checkpoints) == plan.checkpoint_updates
        artifacts = list(run_dir.glob("*.pt"))
        assert len(artifacts) == len(checkpoints) == 10
        assert {path.name for path in artifacts} == {entry["path"] for entry in checkpoints}
        for entry in checkpoints:
            checkpoint = torch.load(run_dir / entry["path"], map_location="cpu", weights_only=True)
            assert checkpoint["update"] == entry["update"]
            assert checkpoint["regime"] == regime
            assert checkpoint["seed"] == SEED
            assert checkpoint["norm"] == norm
        final.append(_weight_bytes(checkpoint["model_state_dict"]))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        expected = _weight_bytes(PolicyNet().state_dict())
    assert initial == [expected] * 4
    assert final[0] == final[1] != initial[0]
    assert len({tuple(state.values()) for state in (final[0], final[2], final[3])}) == 3
    for artifact in outputs[0].iterdir():
        assert artifact.read_bytes() == (outputs[1] / artifact.name).read_bytes(), artifact.name


def test_bc_loss_decreases_in_200_updates_on_d0_subset(tmp_path, monkeypatch):
    (tmp_path / "norm.json").write_bytes((D0 / "norm.json").read_bytes())
    rng = np.random.default_rng(SEED)
    frames, updates = 10_000, 200
    subset = tmp_path / "subset.npz"
    with np.load(D0 / "train" / "shard_000.npz", allow_pickle=False) as shard:
        obs56 = shard["obs56"]
        rows = rng.choice(len(obs56), frames, replace=False)
        np.savez(subset, obs56=obs56[rows], act=shard["act"][rows])

    # Use a fixed smoke-test schedule. A CUR-1 plan always has a multiple of three updates.
    batches = np.stack([rng.choice(frames, BATCH_SIZE, replace=False) for _ in range(updates)])
    plan = BatchPlan(
        train_shards=(subset,), shard_offsets=(0, frames), batches=batches,
        third_batch_counts=(0, 0, 0), dropped_frames=0, phase1_end_update=0,
        checkpoint_updates=tuple(range(20, updates + 1, 20)),
        batch_multiset_hash=sha256(b"".join(sorted(row.tobytes() for row in batches))).hexdigest(),
        batch_sequence_hash=sha256(batches.tobytes()).hexdigest(),
    )
    monkeypatch.setattr(bc, "build_batch_plans", lambda dataset_dir, batch_seed: {"Uniform": plan})
    summary = bc.train_bc(tmp_path, tmp_path / "smoke", regime="Uniform", seed=SEED)
    loss = np.asarray(summary["loss"])
    assert len(loss) == updates
    assert np.isfinite(loss).all()
    assert loss[-20:].mean() < 0.5 * loss[:20].mean()
