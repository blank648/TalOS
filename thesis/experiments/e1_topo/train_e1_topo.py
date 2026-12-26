"""Train the 15 E1-topo policies and export both audited checkpoints per run."""

import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
import yaml

from experiments.e1_topo.plan_e1_topo import (
    DATA,
    EXPECTED_LENGTH,
    EXPECTED_UPDATES,
    RUNS,
    SEEDS,
    require_clean,
    write_json,
)
from ml.dataset.schema import THESIS, file_sha256
from ml.models.policy import PolicyNet, RawObsPolicy, load_norm, normalize_actions, preprocess_obs
from tools.dod import CCR07_REGIMES, _ccr08_batch_digests, check_ccr08_prereg, check_ccr08_training_ready, git


CONFIG = THESIS / "configs/training_e1_topo.yaml"
TRIPLET_DIGESTS = ("initial_weights_sha256", "batch_multiset_hash", "phase2_sequence_hash")


def checkpoint_updates(length: int, updates: int) -> set[int]:
    return {length, *(round(step * updates / 10) for step in range(1, 11))}


def load_frames(root: Path, shards: list[str], norm: dict, mask: tuple[int, ...]):
    """Prepare tensors in the global frame order used by the audited plans."""
    observations, actions = [], []
    for name in shards:
        with np.load(root / name, allow_pickle=False) as shard:
            observations.append(preprocess_obs(torch.from_numpy(shard["obs56"]), norm, mask))
            actions.append(normalize_actions(torch.from_numpy(shard["act"]), norm))
    return torch.cat(observations), torch.cat(actions)


def fit_policy(stage, relative_dir, observations, targets, plan, length, norm, config, regime, seed):
    """Fit one scratch policy and hash the indices consumed by completed updates."""
    output = stage / relative_dir
    output.mkdir(parents=True)
    start = perf_counter()
    torch.manual_seed(seed)
    model = PolicyNet().to(device="cpu", dtype=torch.float32)
    if sum(parameter.numel() for parameter in model.parameters()) != 15_682:
        raise ValueError("Training requires the registered MODEL-1 parameter count")
    weights = sha256()
    for value in model.state_dict().values():
        weights.update(value.numpy().astype("<f4", copy=False).tobytes())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )
    criterion = nn.MSELoss()
    schedule = checkpoint_updates(length, len(plan))
    consumed = np.empty_like(plan)
    checkpoints = {}
    for update, indices in enumerate(torch.from_numpy(plan), start=1):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(observations[indices]), targets[indices])
        final_loss = loss.item()
        if not isfinite(final_loss):
            raise ValueError(f"G8 received a nonfinite loss at {regime}/{seed}/{update}")
        loss.backward()
        optimizer.step()
        consumed[update - 1] = indices.numpy()
        if update in schedule:
            path = relative_dir / f"checkpoint_{update:06d}.pt"
            torch.save(dict(
                model_state_dict=model.state_dict(), regime=regime, seed=seed, update=update, norm=norm,
                masked_obs_indices=tuple(config["masked_obs_indices"]),
                obs_transform_version=config["obs_transform_version"],
            ), stage / path)
            checkpoints[str(update)] = dict(path=path.as_posix(), sha256=file_sha256(stage / path))

    duration = perf_counter() - start
    if not np.array_equal(consumed, plan):
        raise ValueError(f"G8 consumed indices differ from the audited plan for {regime}/{seed}")
    path = relative_dir / "consumed_indices.npy"
    np.save(stage / path, consumed, allow_pickle=False)
    return dict(
        regime=regime, seed=seed, init_seed=seed, batch_seed=seed,
        initial_weights_sha256=weights.hexdigest(), consumed_indices=path.as_posix(),
        checkpoints=checkpoints, final_loss=final_loss, duration_s=duration,
        **_ccr08_batch_digests(consumed, length),
    )


def onnx_parity(path: Path, policy: RawObsPolicy, canonical: np.ndarray) -> dict:
    """Audit the single-file export and record errors in physical action units."""
    model_bytes = path.read_bytes()
    graph = onnx.load_model_from_string(model_bytes)
    onnx.checker.check_model(graph, full_check=True)
    opsets = [item.version for item in graph.opset_import if item.domain in ("", "ai.onnx")]
    if (opsets != [17] or len(graph.graph.input) != 1 or len(graph.graph.output) != 1
            or any(not value.type.tensor_type.shape.dim[0].dim_param
                   for value in (*graph.graph.input, *graph.graph.output))):
        raise ValueError(f"G8 requires an opset 17 export with a dynamic batch dimension in {path.name}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])

    def infer(rows):
        output, = session.run(None, {"obs56": rows})
        if output.shape != (len(rows), 2) or not np.isfinite(output).all():
            raise ValueError(f"G8 received invalid ONNX outputs in {path.name}")
        return output

    def both(rows):
        return infer(rows), np.concatenate([infer(row[None, :]) for row in rows])

    with torch.inference_mode():
        expected = policy(torch.from_numpy(canonical)).numpy()
    dynamic, single = both(canonical)
    dynamic_error = float(np.max(np.abs(dynamic - expected)))
    single_error = float(np.max(np.abs(single - expected)))
    if not np.isfinite(expected).all() or max(dynamic_error, single_error) > 1e-5:
        raise ValueError(f"G8 ONNX parity failed in {path.name}")

    masked = canonical.copy()
    masked[:, 3] += policy.norm["std"][3]
    masked_dynamic, masked_single = both(masked)
    np.testing.assert_array_equal(masked_dynamic, dynamic)
    np.testing.assert_array_equal(masked_single, single)
    active = canonical.copy()
    active[:, 0] += policy.norm["std"][0]
    active_dynamic, active_single = both(active)
    dynamic_change = float(np.max(np.abs(active_dynamic - dynamic)))
    single_change = float(np.max(np.abs(active_single - single)))
    if min(dynamic_change, single_change) <= 1e-5:
        raise ValueError(f"G8 obs56[0] is inactive in {path.name}")
    return dict(max_abs_err_batch1=single_error, max_abs_err_dynamic=dynamic_error,
                obs0_max_change_batch1=single_change, obs0_max_change_dynamic=dynamic_change)


def export_policy(stage, row, update, config, provenance, canonical, norm_digest):
    checkpoint = row["checkpoints"][str(update)]
    pt_path = Path(checkpoint["path"])
    onnx_path = pt_path.with_suffix(".onnx")
    sidecar_path = pt_path.with_suffix(".onnx.json")
    policy = RawObsPolicy.from_checkpoint(stage / pt_path)
    policy.export_onnx(stage / onnx_path)
    parity = onnx_parity(stage / onnx_path, policy, canonical)
    write_json(stage / sidecar_path, dict(
        provenance=provenance, regime=row["regime"], seed=row["seed"], update=update,
        onnx_sha256=file_sha256(stage / onnx_path), checkpoint_sha256=checkpoint["sha256"],
        norm_sha256=norm_digest, masked_obs_indices=config["masked_obs_indices"],
        obs_transform_version=config["obs_transform_version"], **parity,
    ))
    return dict(path=onnx_path.as_posix(), sidecar=sidecar_path.as_posix())


def train() -> None:
    provenance, _ = check_ccr08_prereg(require_empty=False)
    head = provenance["execution_commit"]
    require_clean(head)
    plan_path = RUNS / "plans.json"
    plan_ref = plan_path.relative_to(THESIS.parent).as_posix()
    index = json.loads(plan_path.read_bytes())
    plan_commit = index["provenance"]["execution_commit"]
    if (git("rev-list", "--parents", "-n", "1", head).decode().split() != [head, plan_commit]
            or git("diff-tree", "--no-commit-id", "--name-only", "-r", head).decode().splitlines() != [plan_ref]
            or git("show", f"{head}:{plan_ref}") != plan_path.read_bytes()):
        raise ValueError("The training commit must directly follow the plan commit and contain only plans.json")
    if {path.name for path in RUNS.iterdir()} != {"plans.json", *index["plans"]}:
        raise ValueError("E1-topo training requires the five plans and an empty training destination")
    if any(file_sha256(RUNS / name) != index["plan_sha256"][name] for name in index["plans"]):
        raise ValueError("G7 published plan digest differs from the committed index")
    length, updates, plans, canonical, _ = check_ccr08_training_ready()
    if (length, updates) != (EXPECTED_LENGTH, EXPECTED_UPDATES):
        raise ValueError("G7 training budget differs from the ticket")

    config = yaml.safe_load(CONFIG.read_bytes())
    torch.set_num_threads(config["torch_threads"])
    torch.set_num_interop_threads(config["torch_threads"])
    torch.use_deterministic_algorithms(config["deterministic"])
    norm_path = DATA / "norm.json"
    norm = load_norm(norm_path)
    norm_digest = file_sha256(norm_path)
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    shards = sorted(name for name in manifest["file_sha256"] if name.startswith("train/"))
    observations, targets = load_frames(DATA, shards, norm, tuple(config["masked_obs_indices"]))
    require_clean(head)

    with TemporaryDirectory(prefix=".training-", dir=RUNS) as directory:
        stage = Path(directory)
        runs = []
        for seed in SEEDS:
            triplet = []
            for regime in CCR07_REGIMES:
                relative_dir = Path("policies") / f"{regime.lower()}_{seed}"
                row = fit_policy(stage, relative_dir, observations, targets, plans[regime, seed],
                                 length, norm, config, regime, seed)
                row["exports"] = {
                    str(update): export_policy(stage, row, update, config, provenance, canonical, norm_digest)
                    for update in (length, updates)
                }
                triplet.append(row)
                print(f"Seed {seed} {regime} completed {updates} updates in {row['duration_s']:.3f} s "
                      f"with final loss {row['final_loss']:.9g} and two audited exports.", flush=True)
            for digest in TRIPLET_DIGESTS:
                if len({row[digest] for row in triplet}) != 1:
                    raise ValueError(f"G8 {digest} differs across the seed {seed} triplet")
            runs.extend(triplet)
        if len(list(stage.rglob("*.onnx"))) != 30 or any(stage.rglob("*.onnx.data")):
            raise ValueError("G8 requires exactly 30 single-file ONNX exports")
        write_json(stage / "training.json", dict(
            **config, provenance=provenance, L=length, U=updates, runs=runs,
            config_sha256=file_sha256(CONFIG), dataset_manifest_sha256=file_sha256(manifest_path),
            plans_sha256=file_sha256(plan_path), norm_sha256=norm_digest,
        ))
        require_clean(head)
        (stage / "policies").rename(RUNS / "policies")
        (stage / "training.json").rename(RUNS / "training.json")


if __name__ == "__main__":
    train()
