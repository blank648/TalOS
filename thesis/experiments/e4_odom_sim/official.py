"""Generate and audit the frozen CCR09-02 run from the thesis directory."""

from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
import zlib

import numpy as np

from ml.odom.dataset import (
    K_VALUES, MANEUVERS, SCAN_INTERVALS, SCHEMA, SPLITS, STREAM_NAMES, WARMUP_NS, Rejection,
    build_intervals, control_trajectory, coverage, excitation_samples, generate,
)
from ml.odom.operator import ALPHA, FEATURES, HISTORY, predict
from ml.odom.plant import H_SECONDS, ID_BOUNDS, IMU_NS, OOD_BOUNDS, SCAN_NS, TICK_NS
from ml.odom.ridge import FittingTrajectory, fit_baselines


ROOT = Path(__file__).resolve().parents[2] / "runs/e4_odom_sim"
RUN_FORMAT = "ccr09-02/1"
SOURCE_FILES = (
    "thesis/configs/lidar.yaml",
    "thesis/configs/robot.yaml",
    "thesis/configs/sim.yaml",
    "thesis/configs/intersection.yaml",
    "thesis/experiments/e4_odom_sim/prereg_ccr09.md",
    "thesis/sim2d/vehicle.py",
    "thesis/sim2d/params.py",
    "thesis/pyproject.toml",
    "thesis/uv.lock",
    "thesis/tools/dod_registry.yaml",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _save(root, name, payload):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
    return sha256(payload).hexdigest()


def _npz_bytes(arrays):
    with BytesIO() as stream:
        np.savez_compressed(stream, **arrays)
        return stream.getvalue()


def _read_json(root, name):
    return json.loads((root / name).read_bytes())


def _read_npz(root, name):
    with np.load(root / name, allow_pickle=False) as archive:
        return dict(archive)


def _provenance(execution, paths, git):
    sources = {
        name: sha256(git("show", f"{execution['execution_commit']}:{name}")).hexdigest()
        for name in sorted(set(SOURCE_FILES).union(paths))
    }
    return {
        **execution,
        "source_sha256": sources,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "zlib": zlib.ZLIB_RUNTIME_VERSION,
                    "system": platform.system(), "machine": platform.machine(), "byteorder": sys.byteorder},
        "rng": {"bit_generator": "PCG64", "partition": "SeedSequence(seed).spawn(4)", "child_order": list(STREAM_NAMES)},
    }


def _trajectory_names(split, seed):
    if split == "matched_veh1_control":
        return "control/observed.npz", "control/latent.npz"
    return f"observed/{split}/{seed}.npz", f"latent/{split}/{seed}.npz"


def _add_trajectory(root, artifacts, row):
    observed, latent = _trajectory_names(row.split, row.seed)
    artifacts[observed] = _save(root, observed, _npz_bytes(row.observed))
    artifacts[latent] = _save(root, latent, _npz_bytes(row.latent))
    intervals = build_intervals(row.observed)
    if row.split != "matched_veh1_control":
        _verify_g5(row.observed, intervals, row.seed)
    return {**row.metadata, "observed": observed, "latent": latent, "coverage": coverage(intervals)}, intervals


def _baseline_payloads(calibration, validation, input_hashes):
    nominal, fitted = fit_baselines(calibration, validation)
    payloads = {"baselines/nominal.json": {
        **nominal, "schema": RUN_FORMAT, "alpha": ALPHA, "tau_v_s": 0.30, "tick_ns": TICK_NS,
    }}
    for k, (norm, ridge) in fitted.items():
        norm_name = f"baselines/norm_k{k}.json"
        payloads[norm_name] = {
            "schema": RUN_FORMAT, "k": k, "history": HISTORY, "features": FEATURES, "dtype": "float64",
            "mean": norm.mean.tolist(), "population_std": norm.std.tolist(), "scale": norm.scale.tolist(),
            "std_floor": 1e-6, "unique_windows": norm.count, "calibration_seeds": ridge["fitting_seeds"],
        }
        payloads[f"baselines/ridge_k{k}.json"] = {
            **ridge, "schema": RUN_FORMAT, "normalization": norm_name,
            "normalization_sha256": sha256(_json_bytes(payloads[norm_name])).hexdigest(),
        }
    freeze = {
        "schema": RUN_FORMAT,
        "selection_split": "validation",
        "selection_metric": "pooled_accepted_interval_rmse",
        "tie_break": "larger_lambda",
        "fitting_inputs": input_hashes,
        "artifacts": {name: sha256(_json_bytes(data)).hexdigest() for name, data in payloads.items()},
    }
    return {**payloads, "baselines/freeze.json": freeze}


def _summarize(values):
    combined = np.concatenate(values)
    quantiles = np.quantile(combined, [0.50, 0.95, 0.99], axis=0)
    return {
        "samples": len(combined),
        **{name: {
            "rms": float(np.sqrt(np.mean(combined[:, i]**2))),
            "median": float(quantiles[0, i]),
            "p95": float(quantiles[1, i]),
            "p99": float(quantiles[2, i]),
            "max": float(combined[:, i].max()),
        } for i, name in enumerate(("abs_body_a_y_m_s2", "abs_v_y_m_s", "abs_a0_over_mu_g"))},
    }


def _aggregate(records):
    keys = ("scheduled", "accepted", "rejected", "steady_accepted", "transient_accepted")
    return {
        **{key: sum(record["coverage"][key] for record in records) for key in keys},
        "reasons": {
            reason.name.lower(): sum(record["coverage"]["reasons"][reason.name.lower()] for record in records)
            for reason in Rejection
        },
    }


def _split_definition():
    return {
        "splits": {split: list(seeds) for split, seeds in SPLITS.items()},
        "nested_calibration": {str(k): list(SPLITS["calibration"][:k]) for k in K_VALUES},
    }


def generate_official(root, provenance):
    """Write observed and diagnostic data, freezing baselines before test generation."""
    root.mkdir(exist_ok=False)
    artifacts = {}
    records = {split: [] for split in SPLITS}
    excitation = {split: [] for split in SPLITS}
    fitting = {split: [] for split in ("calibration", "validation")}
    for split, seeds in SPLITS.items():
        for seed in seeds:
            row = generate(seed, split)
            record, intervals = _add_trajectory(root, artifacts, row)
            records[split].append(record)
            excitation[split].append(excitation_samples(row.latent, row.metadata["parameters"]))
            if split in fitting:
                fitting[split].append(FittingTrajectory(seed, split, intervals))
        print(f"{split}: {len(records[split])} trajectories generated and G5 checked.", flush=True)
        if split == "validation":
            input_hashes = {record["observed"]: artifacts[record["observed"]]
                            for training_split in fitting for record in records[training_split]}
            for name, payload in _baseline_payloads(fitting["calibration"], fitting["validation"], input_hashes).items():
                artifacts[name] = _save(root, name, _json_bytes(payload))
            fitting.clear()
            print("Nominal, Ridge and Validation selection frozen before test generation.", flush=True)

    control_record, control = _add_trajectory(root, artifacts, control_trajectory())
    _verify_control(control)
    manifest = {
        "format": RUN_FORMAT,
        "provenance": provenance,
        "schema": SCHEMA,
        "split_definition": _split_definition(),
        "split_sha256": sha256(_json_bytes(_split_definition())).hexdigest(),
        "trajectories": records,
        "control": control_record,
        "coverage": {split: _aggregate(rows) for split, rows in records.items()},
        "lateral_excitation_secondary": {
            "by_split": {split: _summarize(values) for split, values in excitation.items()},
            "by_domain": {
                "id": _summarize(excitation["calibration"] + excitation["validation"] + excitation["id_test"]),
                "ood": _summarize(excitation["ood_test"]),
            },
        },
        "artifacts": artifacts,
    }
    _save(root, "manifest.json", _json_bytes(manifest))


def _verify_g5(observed, intervals, seed):
    """Independently verify each scheduled pair and its rejection reason."""
    scheduled = observed["scan_scheduled_ns"]
    first = WARMUP_NS // SCAN_NS
    expected = np.arange(first, first + SCAN_INTERVALS)
    _require(np.array_equal(intervals.scheduled_index, expected) and len(scheduled) == expected[-1] + 2,
             f"G5: wrong number of scheduled intervals for {seed}")
    endpoint = np.column_stack((expected, expected + 1))
    tick_index = scheduled[endpoint] // TICK_NS
    contributing = tick_index[:, :1] + np.arange(1, SCAN_NS // TICK_NS + 1)
    lost = observed["scan_lost"][endpoint]
    present = ~lost
    score = observed["scan_score"][endpoint]
    pose = observed["scan_pose"][endpoint]
    reported = {
        Rejection.MISSING_SCAN: lost.any(axis=1),
        Rejection.LOW_SCORE: (present & (~np.isfinite(score) | (score < 0.70))).any(axis=1),
        Rejection.INVALID_SCAN_TIME: (present & ((observed["scan_acquisition_ns"][endpoint] != scheduled[endpoint])
                                                 | observed["scan_discontinuity"][endpoint])).any(axis=1),
        Rejection.INVALID_POSE: (present & ~np.isfinite(pose).all(axis=2)).any(axis=1),
        Rejection.INVALID_ORIENTATION: (
            ~np.isfinite(intervals.ticks.yaw[tick_index[:, 0]])
            | ~np.isfinite(intervals.ticks.yaw[contributing]).all(axis=1)),
        Rejection.INVALID_WINDOW: ~intervals.ticks.window_valid[contributing].all(axis=1),
    }
    expected_reasons = sum(mask.astype(np.uint8) * int(reason) for reason, mask in reported.items())
    _require(np.array_equal(expected_reasons, intervals.reasons), f"G5: rejection mismatch for {seed}")
    accepted = expected_reasons == 0
    operator = intervals.operator
    _require(accepted.any() and np.array_equal(operator.ticks, contributing[accepted].ravel())
             and np.all(operator.weights_s == TICK_NS / 1e9) and np.all(operator.duration_s == SCAN_NS / 1e9),
             f"G5: no coverage, interval gap or operator clock mismatch for {seed}")


def _verify_control(intervals):
    _require(coverage(intervals)["accepted"] == SCAN_INTERVALS, "G4: noise-free control lost coverage")
    # Discrete VEH-1 uses an exact arc while ODOM-1 uses right-end yaw quadrature.
    velocity = predict(intervals.ticks)
    operator = intervals.operator
    error = operator.error(velocity, intervals.target)
    rate = intervals.ticks.samples[operator.ticks, 4]
    tick_bound = 0.5 * H_SECONDS**2 * np.abs(rate * velocity[operator.ticks, 0])
    bound = np.add.reduceat(tick_bound, operator.first) / operator.duration_s
    _require(np.all(np.linalg.norm(error, axis=1) <= bound + 1e-10),
             "G4: Nominal deviates from the matched VEH-1 quadrature envelope")


def _verify_record(row, split, seed):
    observed, latent = _trajectory_names(split, seed)
    _require(row["seed"] == seed and row["split"] == split and row["observed"] == observed and row["latent"] == latent
             and row["session_id"] == f"e4_sim_{seed}"
             and sorted(row["maneuvers"]) == sorted(MANEUVERS)
             and row["stream_spawn_keys"] == dict(zip(STREAM_NAMES, [[i] for i in range(4)], strict=True)),
             f"G3: incorrect trajectory provenance for {seed}")
    ood = split == "ood_test"
    bounds = OOD_BOUNDS if ood else ID_BOUNDS
    params = row["parameters"]
    _require(params.keys() == bounds.keys() and all(lo <= params[key] <= hi for key, (lo, hi) in bounds.items())
             and row["battery_id"] == ("sim_low" if ood else "sim_nominal")
             and row["surface_id"] == ("sim_low_friction" if ood else "sim_nominal_friction"),
             f"G4: trajectory outside its declared plant domain for {seed}")


def _verify_observed(observed, seed):
    end_ns = WARMUP_NS + SCAN_INTERVALS * SCAN_NS
    for name, period, count in (("command", TICK_NS, end_ns // TICK_NS),
                                ("imu", IMU_NS, end_ns // IMU_NS + 1),
                                ("lia", IMU_NS, end_ns // IMU_NS + 1),
                                ("scan", SCAN_NS, end_ns // SCAN_NS + 1)):
        sequence = np.arange(count, dtype=np.int64)
        lost = observed[f"{name}_lost"]
        expected = np.where(lost, -1, sequence * period)
        _require(observed[f"{name}_acquisition_ns"].dtype == np.int64
                 and np.array_equal(observed[f"{name}_acquisition_ns"], expected)
                 and np.array_equal(observed[f"{name}_receipt_ns"], expected)
                 and np.array_equal(observed[f"{name}_sequence"], sequence)
                 and not observed[f"{name}_discontinuity"].any() and (name == "scan" or not lost.any()),
                 f"G2/G5: invalid recorded {name} clock or loss flags for {seed}")
    score = observed["scan_score"]
    lost, degraded = observed["scan_lost"], observed["scan_degraded"]
    normal = ~(lost | degraded)
    _require(not (lost & degraded).any() and np.isnan(score[lost]).all()
             and np.isnan(observed["scan_pose"][lost]).all()
             and np.isfinite(observed["scan_pose"][~lost]).all()
             and np.all((0.20 <= score[degraded]) & (score[degraded] <= 0.69))
             and np.all((0.75 <= score[normal]) & (score[normal] <= 1.0)),
             f"G5: invalid scan quality record for {seed}")


def _verify_replay(artifacts, row, replay):
    for key in ("observed", "latent"):
        name = row[key]
        payload = _npz_bytes(getattr(replay, key))
        _require(sha256(payload).hexdigest() == artifacts[name],
                 f"G3/G4: deterministic replay differs for {name}")


def verify_run(root, manifest, provenance):
    """Audit the official dataset read-only, with baseline verification before test data access."""
    _require(manifest["format"] == RUN_FORMAT and manifest["schema"] == SCHEMA, "Wrong run schema")
    _require(manifest["provenance"] == provenance, "G0/G3: run source or runtime provenance mismatch")
    _require(manifest["split_definition"] == _split_definition()
             and manifest["split_sha256"] == sha256(_json_bytes(_split_definition())).hexdigest(),
             "G3: split or calibration membership mismatch")
    artifacts = manifest["artifacts"]
    _require(set(manifest["trajectories"]) == set(SPLITS), "G3: incorrect split set")
    expected_names = {"baselines/nominal.json", "baselines/freeze.json",
                      *(_trajectory_names("matched_veh1_control", 0))}
    for k in K_VALUES:
        expected_names.update((f"baselines/norm_k{k}.json", f"baselines/ridge_k{k}.json"))
    for split, seeds in SPLITS.items():
        for seed in seeds:
            expected_names.update(_trajectory_names(split, seed))
    _require(set(artifacts) == expected_names
             and {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
             == expected_names | {"manifest.json"}, "G3: run artifact set differs from the frozen schema")

    excitation = {split: [] for split in SPLITS}
    fitting = {split: [] for split in ("calibration", "validation")}
    for split, seeds in SPLITS.items():
        records = manifest["trajectories"][split]
        for seed, row in zip(seeds, records, strict=True):
            _verify_record(row, split, seed)
            for name in (row["observed"], row["latent"]):
                _require(_digest(root / name) == artifacts[name], f"SHA-256 mismatch for {name}")
            observed = _read_npz(root, row["observed"])
            _verify_observed(observed, seed)
            intervals = build_intervals(observed)
            _verify_g5(observed, intervals, seed)
            _require(coverage(intervals) == row["coverage"], f"G5: coverage mismatch for {seed}")
            latent = _read_npz(root, row["latent"])
            excitation[split].append(excitation_samples(latent, row["parameters"]))
            if split in fitting:
                fitting[split].append(FittingTrajectory(seed, split, intervals))
            replay = generate(seed, split)
            _require(all(row[key] == value for key, value in replay.metadata.items()),
                     f"G3/G4: replay metadata differs for {seed}")
            _verify_replay(artifacts, row, replay)
        _require(_aggregate(records) == manifest["coverage"][split], f"G5: split coverage mismatch for {split}")
        if split == "validation":
            input_hashes = {row["observed"]: artifacts[row["observed"]]
                            for training_split in fitting for row in manifest["trajectories"][training_split]}
            payloads = _baseline_payloads(fitting["calibration"], fitting["validation"], input_hashes)
            for name, payload in payloads.items():
                _require(_json_bytes(payload) == (root / name).read_bytes() and artifacts[name] == _digest(root / name),
                         f"G3/G6: frozen baseline replay differs for {name}")
            fitting.clear()

    control = manifest["control"]
    control_observed, control_latent = _trajectory_names("matched_veh1_control", 0)
    _require(control["observed"] == control_observed and control["latent"] == control_latent, "G4: wrong control paths")
    control_replay = control_trajectory()
    _require(all(_digest(root / name) == artifacts[name] for name in (control_observed, control_latent)),
             "G4: wrong control artifact digest")
    _verify_replay(artifacts, control, control_replay)
    intervals = build_intervals(_read_npz(root, control_observed))
    _verify_control(intervals)
    _require(coverage(intervals) == control["coverage"] and control["maneuvers"] == control_replay.metadata["maneuvers"],
             "G4/G5: wrong control coverage or maneuvers")
    expected_excitation = {
        "by_split": {split: _summarize(values) for split, values in excitation.items()},
        "by_domain": {
            "id": _summarize(excitation["calibration"] + excitation["validation"] + excitation["id_test"]),
            "ood": _summarize(excitation["ood_test"]),
        },
    }
    _require(expected_excitation == manifest["lateral_excitation_secondary"], "G4: wrong lateral excitation summary")


def main():
    from tools.dod import _ccr09_execution_scope, check_ccr09_prereg, git

    _require(not git("status", "--porcelain"), "Generate the official run on a clean execution commit")
    execution = check_ccr09_prereg(require_empty=False)
    paths = _ccr09_execution_scope(execution["execution_commit"])
    _require(bool(git("check-ignore", str(ROOT.relative_to(ROOT.parents[2])))), "Official run must be gitignored")
    generate_official(ROOT, _provenance(execution, paths, git))
    print(f"Manifest SHA-256 {_digest(ROOT / 'manifest.json')}")


if __name__ == "__main__":
    main()
