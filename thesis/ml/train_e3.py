"""Deterministic CPU training and per-run receipts for CCR06-03."""

import json
import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import mse_loss

from ml.curriculum.batches import BATCH_SIZE, BatchPlan, build_batch_plans
from ml.dataset.schema import file_sha256
from ml.models.e3_inputs import E3_MASK, PrivilegedNorm, load_privileged_norm, transform_neighbors, transform_scan360
from ml.models.e3_models import Teacher1a, Teacher1b
from ml.models.policy import (
    OBS_TRANSFORM_VERSION,
    Normalization,
    PolicyNet,
    load_norm,
    normalize_actions,
    preprocess_obs,
)
from ml.train_bc import _deterministic_training, _load_frames


PHASE1 = 1201
UPDATES = 3603
PARAMETERS = {"T1a": 551202, "T1b": 550338, "S←1a": 15682, "S←1b": 15682}
TEACHERS = {"S←1a": "T1a", "S←1b": "T1b"}
SLUGS = {"T1a": "t1a", "T1b": "t1b", "S←1a": "student_1a", "S←1b": "student_1b"}
ACTION_SCALE = {"v_max": 0.50, "delta_max": 0.4614}
OPTIMIZER = {"name": "AdamW", "lr": 1e-3, "weight_decay": 1e-4}
ALPHA = 0.5


@dataclass(frozen=True)
class TrainingConfig:
    root: Path
    dataset: Path
    bc_root: Path
    provenance: dict[str, str]
    privileged_digest: str


@dataclass(frozen=True)
class TrainingFrames:
    obs: Tensor
    targets: Tensor
    scan_mm: np.ndarray
    neighbors: np.ndarray
    privileged: PrivilegedNorm

    @classmethod
    def load(cls, config: TrainingConfig, plan: BatchPlan, norm: Normalization) -> "TrainingFrames":
        privileged = load_privileged_norm(config.root / "norm_privileged.json", config.privileged_digest)
        obs, actions = _load_frames(plan)
        scan = np.empty((len(obs), 360), dtype=np.uint16)
        neighbors = np.empty((len(obs), 9, 6), dtype=np.float32)
        for path, start, stop in zip(plan.train_shards, plan.shard_offsets, plan.shard_offsets[1:]):
            with np.load(path, allow_pickle=False) as shard:
                ranges, slots = shard["scan360"], shard["nbrs_all"]
            if (
                ranges.shape != (stop - start, 360) or ranges.dtype != np.uint16
                or slots.shape != (stop - start, 9, 6) or slots.dtype != np.float32
            ):
                raise ValueError(f"{path}: invalid privileged frame arrays")
            scan[start:stop], neighbors[start:stop] = ranges, slots
        return cls(obs, normalize_actions(actions, norm), scan, neighbors, privileged)

    def teacher_inputs(self, family: str, raw: Tensor, indices: Tensor) -> tuple[Tensor, ...]:
        if family == "T1b":
            return (raw,)
        rows = indices.numpy()
        scan = transform_scan360(self.scan_mm[rows], self.privileged["scan360"])
        neighbors, padding = transform_neighbors(self.neighbors[rows], self.privileged["nbrs_all"])
        return raw[:, :8], torch.from_numpy(scan), torch.from_numpy(neighbors), torch.from_numpy(padding)


def _validate_consumption(actual: np.ndarray, reference: np.ndarray, bc: dict) -> None:
    if (
        actual.shape != (UPDATES, BATCH_SIZE) or not np.issubdtype(actual.dtype, np.integer)
        or reference.shape != actual.shape or not np.issubdtype(reference.dtype, np.integer)
        or not np.array_equal(actual, reference)
    ):
        raise ValueError("consumed Uniform indices differ from CCR-05")
    ordered = actual.astype("<i8", copy=False)
    sequence = sha256(ordered.tobytes()).hexdigest()
    multiset = sha256(b"".join(sorted(batch.tobytes() for batch in ordered))).hexdigest()
    if (multiset, sequence) != (bc["batch_multiset_hash"], bc["batch_sequence_hash"]):
        raise ValueError("consumed Uniform batch hashes differ from CCR-05")


def _validate_plan(plan: BatchPlan, reference: np.ndarray, bc: dict, seed: int, config: TrainingConfig) -> None:
    protocol = dict(regime="Uniform", seed=seed, batch_seed=seed, init_seed=seed,
                    phase1_end_update=PHASE1, U=UPDATES, manifest_sha256=config.provenance["manifest_sha256"])
    if any(bc.get(key) != value for key, value in protocol.items()) or plan.phase1_end_update != PHASE1:
        raise ValueError(f"seed {seed}: invalid Uniform reference or Phase 1 boundary")
    if (plan.batch_multiset_hash, plan.batch_sequence_hash) != (
        bc["batch_multiset_hash"], bc["batch_sequence_hash"],
    ):
        raise ValueError(f"seed {seed}: Uniform plan hashes differ from CCR-05")
    _validate_consumption(plan.batches, reference, bc)


def _weights_sha256(model: nn.Module) -> str:
    digest = sha256()
    for value in model.state_dict().values():
        digest.update(value.detach().numpy().astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def _checkpoint_metadata(row: dict, norm: Normalization) -> dict:
    fields = ("model", "regime", "seed", "update", "initial_weights_sha256", "provenance")
    return dict(
        ((key, row[key]) for key in fields), norm=norm, masked_obs_indices=list(E3_MASK),
        obs_transform_version=OBS_TRANSFORM_VERSION,
    )


def _verified_checkpoint(path: Path, row: dict, norm: Normalization, model: nn.Module) -> None:
    if file_sha256(path) != row["checkpoint_sha256"]:
        raise ValueError(f"{path}: checkpoint SHA-256 mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    for key, expected in _checkpoint_metadata(row, norm).items():
        if checkpoint.get(key) != expected:
            raise ValueError(f"{path}: checkpoint {key} mismatch")
    state = checkpoint["model_state_dict"]
    if any(weight.dtype != torch.float32 or not torch.isfinite(weight).all() for weight in state.values()):
        raise ValueError(f"{path}: checkpoint must have finite float32 weights")
    model.load_state_dict(state, strict=True)


def _load_teacher(
    config: TrainingConfig, family: str, seed: int, row: dict, norm: Normalization,
) -> nn.Module:
    for key, expected in (
        ("model", family), ("seed", seed), ("update", UPDATES), ("provenance", config.provenance),
    ):
        if row.get(key) != expected:
            raise ValueError(f"{family}, seed {seed}: teacher {key} mismatch")
    teacher = (Teacher1a(norm) if family == "T1a" else Teacher1b(norm)).float()
    _verified_checkpoint(config.root / row["checkpoint"], row, norm, teacher)
    return teacher.eval().requires_grad_(False)


def _student_loss(prediction: Tensor, expert: Tensor, teacher: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
    with torch.no_grad():
        target = teacher(*inputs)
    return ALPHA * mse_loss(prediction, target) + (1 - ALPHA) * mse_loss(prediction, expert)


def _fit_run(
    config: TrainingConfig, model_name: str, seed: int, plan: BatchPlan, bc: dict, reference: np.ndarray,
    frames: TrainingFrames, norm: Normalization, teacher_row: dict | None, deadline: float,
) -> dict:
    family = TEACHERS.get(model_name, model_name)
    teacher = None
    teacher_fields = {}
    if teacher_row is not None:
        teacher = _load_teacher(config, family, seed, teacher_row, norm)
        teacher_fields = dict(
            teacher_model=family, teacher_update=UPDATES, teacher_seed=seed, alpha=ALPHA,
            teacher_sha256_before=teacher_row["checkpoint_sha256"],
            teacher_sha256_after=teacher_row["checkpoint_sha256"],
        )
        torch.manual_seed(seed)
        model = PolicyNet().float()
    else:
        torch.manual_seed(seed)
        model = (Teacher1a(norm) if family == "T1a" else Teacher1b(norm)).float()

    initial = _weights_sha256(model)
    if teacher is not None and initial != bc["initial_weights_sha256"]:
        raise ValueError(f"{model_name}, seed {seed}: initial weights differ from CCR-05")
    count = sum(parameter.numel() for parameter in model.parameters())
    if count != PARAMETERS[model_name]:
        raise ValueError(f"{model_name}: unexpected parameter count {count}")
    dirname = f"{SLUGS[model_name]}_{seed}"
    run_dir = config.root / dirname
    receipt = dict(
        model=model_name, seed=seed, provenance=config.provenance, manifest_sha256=config.provenance["manifest_sha256"],
        norm_sha256=config.provenance["norm_sha256"], masked_obs_indices=list(E3_MASK), parameter_count=count,
        device="cpu", dtype="float32", deterministic=True, optimizer=OPTIMIZER, action_scale=ACTION_SCALE,
        batch_seed=seed, init_seed=seed, regime="Uniform", B=BATCH_SIZE, phase1_end_update=PHASE1, U=UPDATES,
        update=UPDATES, batch_multiset_hash=bc["batch_multiset_hash"], batch_sequence_hash=bc["batch_sequence_hash"],
        consumed_indices=f"{dirname}/consumed_indices.npy", checkpoint=f"{dirname}/checkpoint.pt",
        initial_weights_sha256=initial, **teacher_fields,
    )
    if family == "T1a":
        receipt["norm_privileged_sha256"] = config.privileged_digest

    if run_dir.exists():
        saved = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        if any(saved.get(key) != value for key, value in receipt.items()):
            raise ValueError(f"{run_dir}: completed run receipt differs from this execution")
        if (not math.isfinite(saved["final_loss"]) or saved["final_loss"] < 0
                or not math.isfinite(saved["duration_seconds"]) or saved["duration_seconds"] < 0):
            raise ValueError(f"{run_dir}: invalid training metrics")
        _validate_consumption(np.load(config.root / saved["consumed_indices"], allow_pickle=False), reference, bc)
        _verified_checkpoint(config.root / saved["checkpoint"], saved, norm, model)
        print(f"{model_name} seed={seed}: verified completed run", flush=True)
        return saved

    start = monotonic()
    optimizer = torch.optim.AdamW(model.parameters(), lr=OPTIMIZER["lr"], weight_decay=OPTIMIZER["weight_decay"])
    consumed = np.empty_like(plan.batches, dtype=np.int64)
    batches = torch.from_numpy(plan.batches.copy())
    for update, indices in enumerate(batches, start=1):
        if monotonic() >= deadline:
            raise TimeoutError("CCR06-03 training deadline reached")
        raw, expert = frames.obs[indices], frames.targets[indices]
        inputs = frames.teacher_inputs(family, raw, indices)
        optimizer.zero_grad(set_to_none=True)
        if teacher is None:
            loss = mse_loss(model(*inputs), expert)
        else:
            loss = _student_loss(model(preprocess_obs(raw, norm, E3_MASK)), expert, teacher, inputs)
        loss.backward()
        optimizer.step()
        consumed[update - 1] = indices.numpy()
        final_loss = loss.item()
        if not math.isfinite(final_loss):
            raise ValueError(f"{model_name}, seed {seed}: non-finite loss at update {update}")
        if update % 300 == 0 or update == UPDATES:
            print(f"{model_name} seed={seed} update={update}/{UPDATES} loss={final_loss:.9g}", flush=True)

    if teacher_row is not None:
        after = file_sha256(config.root / teacher_row["checkpoint"])
        if after != receipt["teacher_sha256_before"]:
            raise ValueError(f"{family}, seed {seed}: teacher checkpoint SHA-256 changed during distillation")
        receipt["teacher_sha256_after"] = after
    _validate_consumption(consumed, reference, bc)
    receipt.update(final_loss=final_loss, duration_seconds=monotonic() - start)
    with TemporaryDirectory(prefix=f".{dirname}-", dir=config.root) as staging:
        path = Path(staging)
        checkpoint = path / "checkpoint.pt"
        torch.save(dict(_checkpoint_metadata(receipt, norm), model_state_dict=model.state_dict()), checkpoint)
        receipt["checkpoint_sha256"] = file_sha256(checkpoint)
        np.save(path / "consumed_indices.npy", consumed, allow_pickle=False)
        (path / "run.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        path.replace(run_dir)
    return receipt


def train_seed(config: TrainingConfig, seed: int, bc: dict, deadline: float) -> list[dict]:
    """Run both teachers and both students for one seed within one CPU process."""
    plan = build_batch_plans(config.dataset, batch_seed=seed)["Uniform"]
    reference = np.load(config.bc_root / bc["consumed_indices"], allow_pickle=False)
    _validate_plan(plan, reference, bc, seed, config)
    norm = load_norm(config.dataset / "norm.json")
    if any(norm.get(key) != value for key, value in ACTION_SCALE.items()):
        raise ValueError("D2 action scale differs from CCR-06")
    with _deterministic_training():
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            frames = TrainingFrames.load(config, plan, norm)
            rows = {}
            for name in PARAMETERS:
                teacher_row = rows[TEACHERS[name]] if name in TEACHERS else None
                rows[name] = _fit_run(config, name, seed, plan, bc, reference, frames, norm, teacher_row, deadline)
        finally:
            torch.set_default_dtype(previous_dtype)
    return list(rows.values())
