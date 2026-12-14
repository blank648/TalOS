"""Exercise CCR06-03 training and resume on a short, audited D2-shaped fixture."""

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
import torch
from torch.nn.functional import mse_loss

from experiments.e3_distillation.train_e3 import train_all
from ml import train_e3 as e3
from ml.curriculum.batches import BatchPlan
from ml.dataset.schema import file_sha256
from ml.models.policy import PolicyNet
from ml.train_bc import _deterministic_training


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    dataset = tmp_path / "d2"
    baseline = tmp_path / "bc"
    for path in (root, dataset, baseline):
        path.mkdir()
    rng = np.random.default_rng(42)
    obs = rng.standard_normal((8, 56), dtype=np.float32)
    actions = rng.uniform([0, -0.46], [0.50, 0.46], size=(8, 2)).astype(np.float32)
    scan = rng.integers(10, 6001, size=(8, 360), dtype=np.uint16)
    neighbors = np.zeros((8, 9, 6), dtype=np.float32)
    neighbors[:, 0, 4] = 4
    shard = dataset / "shard.npz"
    np.savez(shard, obs56=obs, act=actions, scan360=scan, nbrs_all=neighbors)
    norm = dict(mean=[0.0] * 56, std=[1.0] * 56, **e3.ACTION_SCALE)
    (dataset / "norm.json").write_text(json.dumps(norm), encoding="utf-8")
    privileged = root / "norm_privileged.json"
    privileged.write_text(json.dumps({
        "scan360": dict(count=1, mean=1.0, std=1.0),
        "nbrs_all": dict(count=1, mean=[0.0] * 4, std=[1.0] * 4),
    }), encoding="utf-8")
    config = e3.TrainingConfig(
        root, dataset, baseline, dict(manifest_sha256="manifest", norm_sha256="norm"), file_sha256(privileged),
    )
    monkeypatch.setattr(e3, "BATCH_SIZE", 4)
    monkeypatch.setattr(e3, "PHASE1", 1)
    monkeypatch.setattr(e3, "UPDATES", 3)
    plans, bc = {}, {}
    with _deterministic_training():
        for seed in range(5):
            first, second = rng.permutation(8).astype("<i8").reshape(2, 4)
            batches = np.stack((first, second, first))
            sequence = sha256(batches.tobytes()).hexdigest()
            multiset = sha256(b"".join(sorted(batch.tobytes() for batch in batches))).hexdigest()
            plans[seed] = BatchPlan((shard,), (0, 8), batches, (1, 0, 0), 4, 1, (3,), multiset, sequence)
            torch.manual_seed(seed)
            initial = sha256(b"".join(w.numpy().astype("<f4").tobytes() for w in PolicyNet().state_dict().values()))
            filename = f"consumed_{seed}.npy"
            np.save(baseline / filename, batches, allow_pickle=False)
            bc[seed] = dict(
                seed=seed, batch_seed=seed, init_seed=seed, regime="Uniform", phase1_end_update=1, U=3,
                manifest_sha256="manifest", batch_multiset_hash=multiset, batch_sequence_hash=sequence,
                consumed_indices=filename, initial_weights_sha256=initial.hexdigest(),
            )
    monkeypatch.setattr(e3, "build_batch_plans", lambda dataset, batch_seed: {"Uniform": plans[batch_seed]})
    return config, bc, plans, norm


def test_official_runner_trains_all_20_even_without_teacher_advantage(protocol, monkeypatch):
    config, bc, _, _ = protocol
    monkeypatch.setattr(e3, "mse_loss", lambda prediction, target: prediction.sum() * 0 + 1)
    rows = train_all(config, bc, workers=1, deadline=float("inf"))
    assert len(rows) == 20
    assert {(row["model"], row["seed"]) for row in rows} == {
        (model, seed) for model in ("T1a", "T1b", "S←1a", "S←1b") for seed in range(5)
    }
    assert all(row["update"] == 3 and row["final_loss"] == 1 for row in rows)
    assert len(list(config.root.rglob("checkpoint.pt"))) == 20

    def unexpected_optimizer(*args, **kwargs):
        pytest.fail("completed runs must resume without optimizing again")

    monkeypatch.setattr(torch.optim, "AdamW", unexpected_optimizer)
    assert train_all(config, bc, workers=1, deadline=float("inf")) == rows
    assert file_sha256(config.root / "norm_privileged.json") == config.privileged_digest


def test_deterministic_cpu_fp32_adamw_and_actual_uniform_consumption(protocol, monkeypatch):
    config, bc, plans, _ = protocol
    optimizers, used = [], []
    adamw = torch.optim.AdamW
    teacher_inputs = e3.TrainingFrames.teacher_inputs

    def observed_adamw(parameters, **kwargs):
        parameters = list(parameters)
        assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in parameters)
        assert torch.are_deterministic_algorithms_enabled() and torch.get_num_threads() == 1
        assert kwargs == {"lr": 1e-3, "weight_decay": 1e-4}
        optimizers.append(kwargs)
        return adamw(parameters, **kwargs)

    def observed_inputs(self, family, raw, indices):
        torch.testing.assert_close(raw, self.obs[indices], rtol=0, atol=0)
        used.append(indices.numpy().copy())
        return teacher_inputs(self, family, raw, indices)

    monkeypatch.setattr(torch.optim, "AdamW", observed_adamw)
    monkeypatch.setattr(e3.TrainingFrames, "teacher_inputs", observed_inputs)
    rows = e3.train_seed(config, 0, bc[0], float("inf"))
    assert len(optimizers) == 4
    for row, actual in zip(rows, np.asarray(used).reshape(4, 3, 4), strict=True):
        recorded = np.load(config.root / row["consumed_indices"], allow_pickle=False)
        np.testing.assert_array_equal(recorded, actual)
        np.testing.assert_array_equal(recorded, plans[0].batches)
        assert row["batch_sequence_hash"] == plans[0].batch_sequence_hash
        assert row["batch_multiset_hash"] == plans[0].batch_multiset_hash

    other = config.root.parent / "repeat"
    other.mkdir()
    (other / "norm_privileged.json").write_bytes((config.root / "norm_privileged.json").read_bytes())
    repeated = e3.train_seed(replace(config, root=other), 0, bc[0], float("inf"))
    assert [row["checkpoint_sha256"] for row in repeated] == [row["checkpoint_sha256"] for row in rows]
    assert [row["final_loss"] for row in repeated] == [row["final_loss"] for row in rows]


def test_online_final_teacher_is_frozen_and_distillation_loss_is_equal_weight(protocol, monkeypatch):
    config, bc, _, _ = protocol
    student_loss = e3._student_loss
    calls = []

    def observed_loss(prediction, expert, teacher, inputs):
        assert not teacher.training
        assert all(not parameter.requires_grad for parameter in teacher.parameters())
        weights = e3._weights_sha256(teacher)
        targets = []

        def capture(module, actual, output):
            assert not torch.is_grad_enabled()
            assert all(a is b for a, b in zip(actual, inputs, strict=True))
            targets.append(output)

        with teacher.register_forward_hook(capture):
            loss = student_loss(prediction, expert, teacher, inputs)
        target, = targets
        assert not torch.equal(expert, target)
        torch.testing.assert_close(loss, (mse_loss(prediction, expert) + mse_loss(prediction, target)) / 2)
        assert e3._weights_sha256(teacher) == weights
        calls.append(type(teacher))
        return loss

    monkeypatch.setattr(e3, "_student_loss", observed_loss)
    rows = {row["model"]: row for row in e3.train_seed(config, 1, bc[1], float("inf"))}
    assert calls == [e3.Teacher1a] * 3 + [e3.Teacher1b] * 3
    for model, family in e3.TEACHERS.items():
        student = rows[model]
        assert (student["teacher_seed"], student["teacher_update"], student["alpha"]) == (1, 3, 0.5)
        assert student["teacher_sha256_before"] == student["teacher_sha256_after"] == rows[family]["checkpoint_sha256"]


def test_student_reseeds_immediately_and_matches_bc_initial_weights(protocol, monkeypatch):
    config, bc, _, _ = protocol
    events = []
    manual_seed = torch.manual_seed
    load_teacher = e3._load_teacher

    def changed_rng(*args):
        teacher = load_teacher(*args)
        torch.manual_seed(97)
        torch.rand(12)
        events.append("teacher loaded")
        return teacher

    def observed_seed(seed):
        events.append(seed)
        return manual_seed(seed)

    def observed_student():
        assert events[-2:] == ["teacher loaded", 4]
        events.append("student initialized")
        return PolicyNet()

    monkeypatch.setattr(e3, "_load_teacher", changed_rng)
    monkeypatch.setattr(torch, "manual_seed", observed_seed)
    monkeypatch.setattr(e3, "PolicyNet", observed_student)
    rows = e3.train_seed(config, 4, bc[4], float("inf"))
    assert events.count("student initialized") == 2
    assert [row["initial_weights_sha256"] for row in rows if row["model"] in e3.TEACHERS] == [
        bc[4]["initial_weights_sha256"],
    ] * 2


def test_rejects_wrong_teacher_seed_update_or_changed_checkpoint(protocol, monkeypatch):
    config, bc, plans, norm = protocol
    reference = plans[0].batches
    with _deterministic_training():
        frames = e3.TrainingFrames.load(config, plans[0], norm)
        row = e3._fit_run(config, "T1a", 0, plans[0], bc[0], reference, frames, norm, None, float("inf"))
        with pytest.raises(ValueError, match="teacher seed"):
            e3._load_teacher(config, "T1a", 1, row, norm)
        with pytest.raises(ValueError, match="teacher update"):
            e3._load_teacher(config, "T1a", 0, dict(row, update=2), norm)
        checkpoint = config.root / row["checkpoint"]
        payload = torch.load(checkpoint, weights_only=True)
        wrong = config.root / "wrong.pt"
        torch.save(dict(payload, update=2), wrong)
        with pytest.raises(ValueError, match="checkpoint update"):
            e3._load_teacher(config, "T1a", 0, dict(row, checkpoint=wrong.name, checkpoint_sha256=file_sha256(wrong)), norm)
        with pytest.raises(ValueError, match="checkpoint SHA-256"):
            e3._load_teacher(config, "T1a", 0, dict(row, checkpoint=wrong.name), norm)

        student_loss = e3._student_loss

        def change_file(*args):
            with checkpoint.open("ab") as stream:
                stream.write(b"changed while training")
            return student_loss(*args)

        monkeypatch.setattr(e3, "_student_loss", change_file)
        with pytest.raises(ValueError, match="changed during distillation"):
            e3._fit_run(config, "S←1a", 0, plans[0], bc[0], reference, frames, norm, row, float("inf"))
    assert not (config.root / "student_1a_0").exists()


def test_rejects_changed_uniform_batch_order_or_student_initialization(protocol):
    config, bc, plans, _ = protocol
    plan = plans[0]
    reordered = plan.batches[[1, 0, 2]]
    plans[0] = replace(plan, batches=reordered)
    with pytest.raises(ValueError, match="consumed Uniform indices"):
        e3.train_seed(config, 0, bc[0], float("inf"))
    assert not list(config.root.rglob("checkpoint.pt"))

    plans[0] = plan
    with pytest.raises(ValueError, match="initial weights differ"):
        e3.train_seed(config, 0, dict(bc[0], initial_weights_sha256="bad"), float("inf"))
    assert not (config.root / "student_1a_0").exists()
