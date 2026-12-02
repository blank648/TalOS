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
from ml.models.policy import (
    OBS_TRANSFORM_VERSION,
    PolicyNet,
    denormalize_actions,
    load_norm,
    normalize_actions,
    normalize_masked_obs_indices,
    normalize_obs,
    preprocess_obs,
)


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


def test_mask_is_exclusive_and_applied_after_zscore():
    norm = load_norm(D0 / "norm.json")
    norm["mean"][3] = 2.0
    obs = torch.arange(2 * 3 * 56, dtype=torch.float64).reshape(2, 3, 56) + 1.0
    original = obs.clone()
    z = normalize_obs(obs, norm)
    assert preprocess_obs(obs, norm).numpy().tobytes() == z.numpy().tobytes()
    masked = preprocess_obs(obs, norm, [3, 3])
    assert torch.all(masked[..., 3] == 0)
    assert not torch.any(torch.signbit(masked[..., 3]))
    assert torch.all(z[..., 0] != 0)
    keep = [index for index in range(56) if index != 3]
    assert masked[..., keep].numpy().tobytes() == z[..., keep].numpy().tobytes()
    assert torch.equal(obs, original)
    assert normalize_masked_obs_indices([55, np.int32(3), 0, 3]) == (0, 3, 55)


@pytest.mark.parametrize("index", [-1, 56, 3.0, True, "3"])
def test_mask_rejects_invalid_indices(index):
    with pytest.raises(ValueError, match=r"integers in \[0, 55\]"):
        normalize_masked_obs_indices([index])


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
        assert summary["masked_obs_indices"] == []
        assert summary["obs_transform_version"] == OBS_TRANSFORM_VERSION
        assert summary["omitted_batches"] == [0, 0, 0]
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
            assert checkpoint["masked_obs_indices"] == ()
            assert checkpoint["obs_transform_version"] == OBS_TRANSFORM_VERSION
        final.append(_weight_bytes(checkpoint["model_state_dict"]))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        expected = _weight_bytes(PolicyNet().state_dict())
    assert initial == [expected] * 4
    assert final[0] == final[1] != initial[0]
    assert len({tuple(state.values()) for state in (final[0], final[2], final[3])}) == 3
    for artifact in outputs[0].iterdir():
        assert artifact.read_bytes() == (outputs[1] / artifact.name).read_bytes(), artifact.name


def test_masked_capped_training_and_boundary_replay(small_dataset, tmp_path, monkeypatch):
    class MaskedPolicy(PolicyNet):
        def forward(self, obs):
            assert torch.all(obs[..., 3] == 0)
            assert torch.any(obs[..., 0] != 0)
            return super().forward(obs)

    monkeypatch.setattr(bc, "PolicyNet", MaskedPolicy)
    caps = (1, 2, 1)
    plan = build_batch_plans(small_dataset, batch_seed=SEED, max_third_batches=caps)["Uniform"]
    run_dir = tmp_path / "masked"
    summary = bc.train_bc(
        small_dataset, run_dir, regime="Uniform", seed=SEED, masked_obs_indices=[3, 3], max_third_batches=caps,
    )
    assert summary == json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["masked_obs_indices"] == [3]
    assert summary["obs_transform_version"] == OBS_TRANSFORM_VERSION
    assert summary["omitted_batches"] == list(plan.omitted_batches)
    assert any(summary["omitted_batches"])
    assert summary["batch_sequence_hash"] == plan.batch_sequence_hash
    assert (summary["phase1_end_update"], summary["U"]) == (4, 12)

    references = []
    for entry in summary["checkpoints"]:
        path = run_dir / entry["path"]
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert checkpoint["masked_obs_indices"] == (3,)
        assert checkpoint["obs_transform_version"] == OBS_TRANSFORM_VERSION
        if entry["update"] <= plan.phase1_end_update:
            references.append(path)

    norm = load_norm(small_dataset / "norm.json")
    rng_before = torch.get_rng_state()
    model = bc.replay_boundary_model(plan, norm, SEED, masked_obs_indices=(3,), reference_checkpoints=references)
    assert torch.equal(torch.get_rng_state(), rng_before)
    boundary = torch.load(references[-1], map_location="cpu", weights_only=True)
    assert boundary["update"] == plan.phase1_end_update
    assert _weight_bytes(model.state_dict()) == _weight_bytes(boundary["model_state_dict"])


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
