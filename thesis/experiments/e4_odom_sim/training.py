"""Execute and verify the official CCR09-03 training and evaluation artifacts."""

from hashlib import sha256
from io import BytesIO

import numpy as np
import onnx
import onnxruntime
import torch

from ml.odom.dataset import K_VALUES, SPLITS, WARMUP_NS, build_intervals, coverage
from ml.odom.evaluation import (
    LABEL, contrasts, evaluate_trajectory, seed_average, split_summary, trajectory_rmse, validation_decision,
)
from ml.odom.network import (
    BATCH_SIZE, LEARNING_RATE, PARAMETERS, SEEDS, UPDATES, WEIGHT_DECAY,
    ResidualOdomNet, assemble_intervals, batch_schedule, deterministic_cpu, train,
)
from ml.odom.onnx_export import EDGE_NAMES, OPSET, PARITY_LIMIT, check_export, edge_windows, export_bytes
from ml.odom.operator import predict
from ml.odom.ridge import FittingTrajectory, normalization, residual_velocity

from .official import (
    ROOT, _digest, _json_bytes, _npz_bytes, _provenance, _read_json, _read_npz, _require, _save, _verify_g5,
)


SCHEMA = "ccr09-03/1"
DATASET_SHA256 = "477b46c01d4afceb4e18b1edca2b7b517b30e95887f4ea343fa48bf080bebb0a"
OUTPUT_DIRS = ("training", "onnx")
TRAINING = "training/manifest.json"
SELECTION = "training/selection.json"
EVALUATION = "training/evaluation.json"
EXPORTS = "onnx/manifest.json"
RECEIPT = "training/receipt.json"
REAL = "onnx/real_windows.npy"
FIXTURE = "onnx/mlp_k20_s0.onnx"
HELD_OUT = ("id_test", "ood_test")
RUNS = tuple((k, seed) for k in K_VALUES for seed in SEEDS)
PLAN = {
    "architecture": [50, 64, 32, 2], "hidden_activation": "ReLU", "parameters": PARAMETERS,
    "device": "cpu", "threads": 1, "dtype": "float32", "optimizer": "AdamW",
    "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "batch_intervals": BATCH_SIZE,
    "updates_per_run": UPDATES, "total_updates": len(RUNS) * UPDATES,
    "initialization": "PyTorch Linear defaults; CPU seed equals run seed",
    "schedule": "PCG64(run seed); concatenate full permutations of accepted intervals and truncate after update 4000",
}


def run_name(k, seed):
    return f"mlp_k{k}_s{seed}"


def _provenance_training(execution, paths, git):
    provenance = _provenance(execution, paths, git)
    provenance["runtime"].update(torch=str(torch.__version__), onnx=onnx.__version__,
                                 onnxruntime=onnxruntime.__version__)
    provenance["source_sha256"].update({
        name: sha256(git("show", f"{execution['execution_commit']}:{name}")).hexdigest()
        for name in git("ls-tree", "-r", "--name-only", execution["execution_commit"],
                        "--", "thesis/ml/odom", "thesis/experiments/e4_odom_sim").decode().splitlines()
    })
    return provenance


def _artifact_names(root, *, output):
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
            and (path.relative_to(root).parts[0] in OUTPUT_DIRS) == output}


class Dataset:
    """Open and verify only the allowed partition files at each evaluation stage."""

    def __init__(self, root):
        self.root = root
        self.selection_sha256 = None
        self.test_started = False
        _require(_digest(root / "manifest.json") == DATASET_SHA256, "G3: frozen dataset manifest SHA-256 mismatch")
        self.manifest = _read_json(root, "manifest.json")
        self.artifacts = self.manifest["artifacts"]
        _require(_artifact_names(root, output=False) == self.artifacts.keys() | {"manifest.json"},
                 "G3: frozen CCR09-02 artifact inventory changed")

    def open(self, name, *, archive=False):
        if any(split in name.split("/") for split in HELD_OUT):
            _require(self.selection_sha256 is not None, "G8: attempted to open test before Validation freeze")
            if not self.test_started:
                _require(_digest(self.root / SELECTION) == self.selection_sha256, "G8: Validation freeze changed")
                self.test_started = True
        _require(self.artifacts[name] == _digest(self.root / name), f"G3: frozen dataset SHA-256 mismatch for {name}")
        return (_read_npz if archive else _read_json)(self.root, name)

    def partition(self, split, *, latent=False):
        for seed, row in zip(SPLITS[split], self.manifest["trajectories"][split], strict=True):
            _require(row["seed"] == seed, f"G3: partition order changed for {split}")
            observed = self.open(row["observed"], archive=True)
            data = build_intervals(observed)
            _verify_g5(observed, data, seed)
            _require(coverage(data) == row["coverage"], f"G5: frozen mask coverage changed for {seed}")
            state = self.open(row["latent"], archive=True) if latent else None
            yield seed, observed, data, state

    def freeze_selection(self, payload, *, audit=False):
        source = _json_bytes(payload)
        if audit:
            _require((self.root / SELECTION).read_bytes() == source, "G8: frozen Validation selection replay differs")
            self.selection_sha256 = sha256(source).hexdigest()
        else:
            self.selection_sha256 = _save(self.root, SELECTION, source)
        return self.selection_sha256

    def verify_unchanged(self):
        _require(self.selection_sha256 is not None and _digest(self.root / SELECTION) == self.selection_sha256,
                 "G8: missing or changed Validation freeze")
        _require(_digest(self.root / "manifest.json") == DATASET_SHA256
                 and _artifact_names(self.root, output=False) == self.artifacts.keys() | {"manifest.json"},
                 "G3: frozen CCR09-02 inventory or manifest changed")
        for name, expected in self.artifacts.items():
            _require(_digest(self.root / name) == expected, f"G3: frozen dataset SHA-256 mismatch for {name}")


def _fitting(dataset):
    freeze = dataset.open("baselines/freeze.json")
    _require(freeze["selection_split"] == "validation"
             and all(dataset.artifacts[name] == digest for name, digest in
                     (freeze["fitting_inputs"] | freeze["artifacts"]).items()),
             "G6: frozen baselines do not match dataset inputs")
    calibration = [FittingTrajectory(seed, "calibration", intervals)
                   for seed, _, intervals, _ in dataset.partition("calibration")]
    norms, ridges = {}, {}
    for k in K_VALUES:
        norm_name = f"baselines/norm_k{k}.json"
        metadata = dataset.open(norm_name)
        norm = normalization(calibration[:k])
        _require(metadata["calibration_seeds"] == list(SPLITS["calibration"][:k])
                 and metadata["unique_windows"] == norm.count
                 and np.array_equal(metadata["mean"], norm.mean)
                 and np.array_equal(metadata["population_std"], norm.std)
                 and np.array_equal(metadata["scale"], norm.scale), f"G6: K={k} normalization replay differs")
        ridge_name = f"baselines/ridge_k{k}.json"
        ridge = dataset.open(ridge_name)
        _require(ridge["normalization_sha256"] == dataset.artifacts[norm_name]
                 and ridge["fitting_seeds"] == metadata["calibration_seeds"], f"G6: K={k} invalid Ridge inputs")
        norms[k] = (norm, dataset.artifacts[norm_name])
        ridges[k] = np.asarray(ridge["beta"])
    return calibration, norms, ridges


def _model_arrays(model):
    return {name: tensor.numpy() for name, tensor in model.state_dict().items()}


def _verify_artifact(root, name, expected):
    _require(_digest(root / name) == expected, f"CCR09-03 artifact SHA-256 mismatch for {name}")


def _train_models(dataset, calibration, norms, provenance, *, audit=False):
    root = dataset.root
    models, runs = {}, []
    recorded = _read_json(root, TRAINING) if audit else None
    if audit:
        _require([(r["k"], r["seed"]) for r in recorded["runs"]] == list(RUNS), "G7: incorrect run inventory")
    for k in K_VALUES:
        norm, norm_hash = norms[k]
        batch = assemble_intervals([row.intervals for row in calibration[:k]])
        sample_count = len(batch.windows)
        for seed in SEEDS:
            name = run_name(k, seed)
            checkpoint = f"training/{name}.npz"
            batch_file = f"training/{name}_schedule.npz"
            if audit:
                logged = recorded["runs"][len(runs)]
                _verify_artifact(root, checkpoint, logged["checkpoint_sha256"])
                _verify_artifact(root, batch_file, logged["schedule_sha256"])
                saved = _read_npz(root, checkpoint)
                model = ResidualOdomNet(norm.mean, norm.scale).eval()
                expected = _model_arrays(model)
                _require(saved.keys() == expected.keys() and all(
                    saved[key].shape == val.shape and saved[key].dtype == val.dtype and np.isfinite(saved[key]).all()
                    for key, val in expected.items()) and all(np.array_equal(saved[key], expected[key])
                    for key in ("mean", "scale")), f"G7: invalid checkpoint schema for {name}")
                model.load_state_dict({key: torch.from_numpy(value) for key, value in saved.items()})
                schedule = batch_schedule(sample_count, seed)
                _require(np.array_equal(_read_npz(root, batch_file)["interval_indices"], schedule),
                         f"G7: shuffled schedule replay differs for {name}")
                final_loss = logged["final_batch_loss"]
                _require(np.isfinite(final_loss) and final_loss >= 0, f"G7: invalid training loss for {name}")
            else:
                model, schedule, final_loss = train(batch, norm.mean, norm.scale, seed)
                _save(root, checkpoint, _npz_bytes(_model_arrays(model)))
                _save(root, batch_file, _npz_bytes({"interval_indices": schedule}))
                print(f"K={k} seed={seed}: {UPDATES:,} updates completed.", flush=True)
            _require(sum(p.numel() for p in model.parameters() if p.requires_grad) == PARAMETERS,
                     "G7: invalid trainable parameter count")
            models[k, seed] = model
            runs.append({
                "k": k, "seed": seed, "updates": UPDATES, "accepted_fitting_intervals": sample_count,
                "calibration_seeds": [row.seed for row in calibration[:k]], "normalization_sha256": norm_hash,
                "checkpoint": checkpoint, "checkpoint_sha256": _digest(root / checkpoint),
                "schedule": batch_file, "schedule_sha256": _digest(root / batch_file),
                "schedule_indices_sha256": sha256(schedule.tobytes()).hexdigest(), "final_batch_loss": final_loss,
            })
    manifest = {
        "schema": SCHEMA, "provenance": provenance, "plan": PLAN, "dataset_manifest_sha256": DATASET_SHA256,
        "split_sha256": dataset.manifest["split_sha256"], "runs": runs,
    }
    if audit:
        _require(recorded == manifest, "G7: training manifest replay differs")
    else:
        _save(root, TRAINING, _json_bytes(manifest))
    return models


def velocities(intervals, norms, ridges, models):
    output = {"nominal": predict(intervals.ticks)}
    for k in K_VALUES:
        output[f"ridge_k{k}"] = predict(intervals.ticks,
            lambda windows: residual_velocity(ridges[k], norms[k][0], windows))
        for seed in SEEDS:
            output[run_name(k, seed)] = predict(intervals.ticks, models[k, seed].residual)
    return output


def _validation(dataset, norms, ridges, models):
    values = {}
    for seed, _, intervals, _ in dataset.partition("validation"):
        scores = {model: trajectory_rmse(intervals.operator.error(velocity, intervals.target))
                  for model, velocity in velocities(intervals, norms, ridges, models).items()}
        for k in K_VALUES:
            scores[f"mlp_k{k}"] = float(np.mean([scores[run_name(k, s)] for s in SEEDS]))
        values[str(seed)] = scores
    means = {model: float(np.mean([row[model] for row in values.values()])) for model in next(iter(values.values()))}
    for model, name in {"nominal": "baselines/nominal.json", **{f"ridge_k{k}": f"baselines/ridge_k{k}.json"
                                                             for k in K_VALUES}}.items():
        baseline = dataset.open(name)["validation"]["mean_trajectory_rmse_m_s"]
        _require(np.isclose(baseline, means[model], rtol=0, atol=1e-14), f"G6: {model} Validation score differs")
    return {
        "schema": SCHEMA, "label": LABEL, "partition": "validation", "dataset_manifest_sha256": DATASET_SHA256,
        "training_manifest_sha256": _digest(dataset.root / TRAINING), "metric": "mean trajectory interval RMSE (m/s)",
        "trajectory_rmse_m_s": values, "input_sha256": {
            row["observed"]: dataset.artifacts[row["observed"]] for row in dataset.manifest["trajectories"]["validation"]
        },
        "decision": validation_decision(means),
    }


def _evaluate(dataset, norms, ridges, models):
    splits, real_windows, sample_index = {}, [], []
    for split in ("validation", *HELD_OUT):
        rows = []
        for seed, observed, data, latent in dataset.partition(split, latent=True):
            row = evaluate_trajectory(observed, data, latent, velocities(data, norms, ridges, models))
            for k in K_VALUES:
                row["models"][f"mlp_k{k}"] = seed_average([row["models"][run_name(k, s)] for s in SEEDS])
            rows.append({"seed": seed, **row})
            if split in HELD_OUT:
                ticks = data.ticks
                valid = np.flatnonzero(ticks.window_valid & (ticks.time_ns > WARMUP_NS))
                _require(len(valid) >= 20, f"G7: insufficient scored windows for {seed}")
                indices = valid[np.linspace(0, len(valid) - 1, 20, dtype=int)]
                real_windows.append(ticks.windows[indices].astype(np.float32))
                sample_index.append({"split": split, "seed": seed, "tick_indices": indices.tolist()})
        splits[split] = {"trajectories": rows, "summary": split_summary(rows)}
    payload = {
        "schema": SCHEMA, "label": LABEL, "dataset_manifest_sha256": DATASET_SHA256,
        "training_manifest_sha256": _digest(dataset.root / TRAINING),
        "validation_selection_sha256": dataset.selection_sha256,
        "drift_window_start_s": list(range(0, 60, 10)), "splits": splits, "contrasts": contrasts(splits),
    }
    return payload, np.concatenate(real_windows), sample_index


def _npy_bytes(array):
    with BytesIO() as stream:
        np.save(stream, array, allow_pickle=False)
        return stream.getvalue()


def _exports(dataset, norms, models, real, sample_index, *, audit=False):
    root = dataset.root
    real_bytes = _npy_bytes(real)
    if audit:
        _require((root / REAL).read_bytes() == real_bytes, "G7: real parity window set differs")
    else:
        _save(root, REAL, real_bytes)
    real_hash = sha256(real_bytes).hexdigest()
    training_manifest = _read_json(root, TRAINING)
    training_hash = _digest(root / TRAINING)
    artifacts = {}
    for run in training_manifest["runs"]:
        k, seed = run["k"], run["seed"]
        name = run_name(k, seed)
        model = models[k, seed]
        onnx_file = f"onnx/{name}.onnx"
        edge_file = f"onnx/{name}_edges.npy"
        sidecar = f"onnx/{name}.json"
        norm = norms[k][0]
        edges = edge_windows(norm.mean, norm.std)
        edge_bytes = _npy_bytes(edges)
        if audit:
            _require((root / edge_file).read_bytes() == edge_bytes, f"G7: {name} parity edges differ")
            source = (root / onnx_file).read_bytes()
        else:
            _save(root, edge_file, edge_bytes)
            source = export_bytes(model)
            _save(root, onnx_file, source)
        errors = check_export(source, model, real, edges)
        metadata = {
            "schema": SCHEMA, "k": k, "seed": seed, "opset": OPSET, "external_data": False,
            "execution_commit": training_manifest["provenance"]["execution_commit"],
            "dataset_manifest_sha256": DATASET_SHA256, "training_manifest_sha256": training_hash,
            "validation_selection_sha256": dataset.selection_sha256, "real_windows_sha256": real_hash,
            "real_count": len(real), "edge_names": list(EDGE_NAMES), "edge_windows": edge_file,
            "edge_windows_sha256": sha256(edge_bytes).hexdigest(), "normalization_sha256": run["normalization_sha256"],
            "checkpoint_sha256": run["checkpoint_sha256"], "schedule_sha256": run["schedule_sha256"],
            "onnx": onnx_file, "onnx_sha256": sha256(source).hexdigest(),
            "fixture": onnx_file == FIXTURE, "max_abs_errors": errors, "max_abs_error": max(errors.values()),
        }
        if audit:
            _require(_read_json(root, sidecar) == metadata, f"G7: {name} export sidecar differs")
        else:
            _save(root, sidecar, _json_bytes(metadata))
        artifacts[name] = {"sidecar": sidecar, "sidecar_sha256": _digest(root / sidecar), **metadata}
    return {
        "schema": SCHEMA, "fixture": FIXTURE, "real_windows": REAL, "real_windows_sha256": real_hash,
        "sample_index": sample_index, "tolerance": PARITY_LIMIT, "exports": artifacts,
        "max_abs_error": max(row["max_abs_error"] for row in artifacts.values()),
    }


def _run(root, provenance, *, audit=False):
    deterministic_cpu()
    dataset = Dataset(root)
    if not audit:
        _require(not any((root / folder).exists() for folder in OUTPUT_DIRS),
                 "CCR09-03 output directories already exist")
    calibration, norms, ridges = _fitting(dataset)
    models = _train_models(dataset, calibration, norms, provenance, audit=audit)
    selection = _validation(dataset, norms, ridges, models)
    dataset.freeze_selection(selection, audit=audit)
    if not audit:
        print("Validation selection frozen before opening the ID and OOD test partitions.", flush=True)
    evaluation, real, source_index = _evaluate(dataset, norms, ridges, models)
    for seed, row in zip(SPLITS["validation"], evaluation["splits"]["validation"]["trajectories"], strict=True):
        _require({name: score["rmse_m_s"]["total"] for name, score in row["models"].items()}
                 == selection["trajectory_rmse_m_s"][str(seed)], "G8: Validation score changed after freeze")
    exports = _exports(dataset, norms, models, real, source_index, audit=audit)
    for name, payload in ((EVALUATION, evaluation), (EXPORTS, exports)):
        if audit:
            _require((root / name).read_bytes() == _json_bytes(payload), f"G7/G8 replay differs for {name}")
        else:
            _save(root, name, _json_bytes(payload))
    dataset.verify_unchanged()
    inventory = {TRAINING, SELECTION, EVALUATION, EXPORTS, REAL}
    for k, seed in RUNS:
        name = run_name(k, seed)
        inventory.update((f"training/{name}.npz", f"training/{name}_schedule.npz", f"onnx/{name}.onnx",
                          f"onnx/{name}.json", f"onnx/{name}_edges.npy"))
    _require(_artifact_names(root, output=True) == inventory | ({RECEIPT} if audit else set()),
             "G7/G8: unexpected or missing output files")
    receipt = {"schema": SCHEMA, "dataset_manifest_sha256": DATASET_SHA256,
               "artifacts": {name: _digest(root / name) for name in sorted(inventory)}}
    if audit:
        _require((root / RECEIPT).read_bytes() == _json_bytes(receipt), "G7/G8: output receipt replay differs")
    else:
        _save(root, RECEIPT, _json_bytes(receipt))
    return receipt, exports["max_abs_error"]


def main():
    from tools.dod import _ccr09_training_scope, check_ccr09_prereg, git

    execution = check_ccr09_prereg(require_empty=False)
    paths = _ccr09_training_scope(execution["execution_commit"], require_execution_head=True)
    receipt, error = _run(ROOT, _provenance_training(execution, paths, git))
    for name in (TRAINING, SELECTION, EVALUATION, EXPORTS, FIXTURE):
        print(f"{name} SHA-256 {receipt['artifacts'][name]}")
    print(f"Maximum ONNX parity error {error:.9g}")


if __name__ == "__main__":
    main()
