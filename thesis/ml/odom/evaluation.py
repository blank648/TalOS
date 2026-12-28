"""Frozen trajectory metrics and paired trajectory comparisons for E4-SIM."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .dataset import K_VALUES, SCAN_THRESHOLD, SCHEMA, WARMUP_NS
from .operator import IntervalOperator, base_pose, rotate
from .plant import DEFAULT_EXTRINSIC, IMU_NS, NS_PER_SECOND, SCAN_NS, TICK_NS


LABEL = "E4-SIM — synthetic pre-hardware evaluation."
DRIFT_NS = 10 * NS_PER_SECOND
BOOTSTRAP_SEED = 24_000_000
BOOTSTRAP_RESAMPLES = 10_000
RMSE_FIELDS = ("total", "longitudinal", "lateral", "steady", "transient", "stationary")
LATENT_FIELDS = ("interval", "pointwise_total", "pointwise_longitudinal", "pointwise_lateral")


def trajectory_rmse(error):
    return float(np.sqrt(np.mean(np.sum(error**2, axis=1)))) if len(error) else None


def _reference_target(poses, left, right):
    return rotate(-poses[left, 2], poses[right, :2] - poses[left, :2])


def _eligible_drift(observed, ticks):
    times = WARMUP_NS + np.arange(7, dtype=np.int64) * DRIFT_NS
    scan = np.searchsorted(observed["scan_scheduled_ns"], times)
    pose = base_pose(observed["scan_pose"], frame=SCHEMA["pose_frame"], extrinsic=DEFAULT_EXTRINSIC)
    score = observed["scan_score"][scan]
    valid_scan = (~observed["scan_lost"][scan] & ~observed["scan_discontinuity"][scan]
                  & (observed["scan_acquisition_ns"][scan] == times)
                  & np.isfinite(score) & (score >= SCAN_THRESHOLD) & np.isfinite(pose[scan]).all(axis=1))
    start_ticks = np.searchsorted(ticks.time_ns, times[:-1])
    contributors = start_ticks[:, None] + np.arange(1, DRIFT_NS // TICK_NS + 1)
    eligible = (valid_scan[:-1] & valid_scan[1:] & np.isfinite(ticks.yaw[start_ticks])
                & np.isfinite(ticks.yaw[contributors]).all(axis=1) & ticks.window_valid[contributors].all(axis=1))
    return times, scan, pose, eligible


def _drift(operator, velocity, target, eligible):
    values = np.linalg.norm(operator.displacement(velocity) - target, axis=1) if eligible.any() else []
    by_window = [None] * 6
    for index, value in zip(np.flatnonzero(eligible), values, strict=True):
        by_window[index] = float(value)
    return {"by_window_m": by_window, "mean_m": _mean(values)}


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def evaluate_trajectory(observed, intervals, latent, velocities):
    """Score all predictions against exactly the same observed and latent masks."""
    ticks = intervals.ticks
    accepted = intervals.reasons == 0
    steady = intervals.steady[accepted]
    stationary_ticks = np.zeros(len(ticks.time_ns), dtype=bool)
    recent_speed = sliding_window_view(ticks.samples[1:, 0], 50)
    stationary_ticks[50:] = ticks.steady[50:] & (recent_speed.max(axis=1) <= 0.01)
    stationary = stationary_ticks[intervals.operator.ticks].reshape(len(steady), -1).all(axis=1)
    times, scan, pose, eligible = _eligible_drift(observed, ticks)
    starts, ends = times[:-1][eligible], times[1:][eligible]
    drift_operator = IntervalOperator.from_times(ticks.time_ns, ticks.yaw, starts, ends)
    drift_target = _reference_target(pose, scan[:-1][eligible], scan[1:][eligible])

    state = latent["state"][ticks.time_ns // IMU_NS]
    scan_times = observed["scan_scheduled_ns"]
    left = intervals.scheduled_index[accepted]
    scan_start, scan_end = scan_times[left], scan_times[left + 1]
    latent_operator = IntervalOperator.from_times(ticks.time_ns, state[:, 2], scan_start, scan_end)
    latent_target = _reference_target(state, scan_start // TICK_NS, scan_end // TICK_NS)
    latent_drift_operator = IntervalOperator.from_times(ticks.time_ns, state[:, 2], starts, ends)
    latent_drift_target = _reference_target(state, starts // TICK_NS, ends // TICK_NS)
    contributing = intervals.operator.ticks
    vx = state[contributing, 3]
    physical_velocity = np.column_stack((vx, vx * np.tan(state[contributing, 6])))
    scores = {}
    for model, velocity in velocities.items():
        error = intervals.operator.error(velocity, intervals.target)
        pointwise = velocity[contributing] - physical_velocity
        scores[model] = {
            "rmse_m_s": {
                "total": trajectory_rmse(error),
                "longitudinal": trajectory_rmse(error[:, :1]),
                "lateral": trajectory_rmse(error[:, 1:]),
                "steady": trajectory_rmse(error[steady]),
                "transient": trajectory_rmse(error[~steady]),
                "stationary": trajectory_rmse(error[stationary]),
            },
            "drift": _drift(drift_operator, velocity, drift_target, eligible),
            "latent_rmse_m_s": {
                "interval": trajectory_rmse(latent_operator.error(velocity, latent_target)),
                "pointwise_total": trajectory_rmse(pointwise),
                "pointwise_longitudinal": trajectory_rmse(pointwise[:, :1]),
                "pointwise_lateral": trajectory_rmse(pointwise[:, 1:]),
            },
            "latent_drift": _drift(latent_drift_operator, velocity, latent_drift_target, eligible),
        }
    return {
        "accepted_scheduled_scan_indices": left.tolist(),
        "steady_count": int(steady.sum()),
        "transient_count": int((~steady).sum()),
        "stationary_count": int(stationary.sum()),
        "eligible_drift_windows": eligible.tolist(),
        "models": scores,
    }


def _average(values):
    return _mean([value for value in values if value is not None])


def seed_average(rows):
    averaged = {}
    for group, fields in (("rmse_m_s", RMSE_FIELDS), ("latent_rmse_m_s", LATENT_FIELDS)):
        averaged[group] = {field: _average([row[group][field] for row in rows]) for field in fields}
    for group in ("drift", "latent_drift"):
        windows = [_average(values) for values in zip(*(row[group]["by_window_m"] for row in rows), strict=True)]
        averaged[group] = {"by_window_m": windows, "mean_m": _average(windows)}
    return averaged


def _summarize_drift(rows, group):
    windows = [v for row in rows for v in row[group]["by_window_m"] if v is not None]
    return {
        "mean_m": _mean(windows),
        "median_m": float(np.median(windows)) if windows else None,
        "p95_m": float(np.percentile(windows, 95)) if windows else None,
        "count": len(windows),
        "mean_trajectory_m": _average([row[group]["mean_m"] for row in rows]),
    }


def split_summary(records):
    first = records[0]["models"]
    summary = {}
    for model in first:
        rows = [record["models"][model] for record in records]
        summary[model] = {
            "rmse_m_s": {field: _average([row["rmse_m_s"][field] for row in rows]) for field in RMSE_FIELDS},
            "latent_rmse_m_s": {field: _average([row["latent_rmse_m_s"][field] for row in rows])
                               for field in LATENT_FIELDS},
            "drift": _summarize_drift(rows, "drift"),
            "latent_drift": _summarize_drift(rows, "latent_drift"),
            "trajectory_count": len(rows),
        }
    return summary


def validation_decision(scores):
    names = {str(k): (f"mlp_k{k}", f"ridge_k{k}", "nominal") for k in K_VALUES}
    per_k = {}
    for k, (mlp, ridge, nominal) in names.items():
        a, b, c = (scores[name] for name in (mlp, ridge, nominal))
        winner = mlp if a <= 0.95 * b and a < c else ridge if b < c else nominal
        per_k[k] = {"winner": winner, "mean_trajectory_rmse_m_s": {mlp: a, ridge: b, nominal: c}}
    best = min((name for group in names.values() for name in group), key=scores.__getitem__)
    return {"per_k": per_k, "overall_candidate": per_k["20"]["winner"],
            "descriptive_best": {"model": best, "mean_trajectory_rmse_m_s": scores[best]}}


def paired_contrast(lhs, rhs):
    a, b = np.asarray(lhs), np.asarray(rhs)
    delta = a - b
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    sample = rng.integers(len(delta), size=(BOOTSTRAP_RESAMPLES, len(delta)))
    return {
        "difference_m_s": float(delta.mean()),
        "ci95_m_s": np.percentile(delta[sample].mean(axis=1), [2.5, 97.5]).tolist(),
        "relative_reduction": float(-delta.mean() / b.mean()),
        "trajectory_differences_m_s": delta.tolist(),
    }


def contrasts(splits):
    results = {}
    for split, data in splits.items():
        results[split] = {}
        for k in K_VALUES:
            mlp, ridge = f"mlp_k{k}", f"ridge_k{k}"
            for a, b in ((mlp, ridge), (mlp, "nominal"), (ridge, "nominal")):
                rows = data["trajectories"]
                lhs, rhs = ([row["models"][model]["rmse_m_s"]["total"] for row in rows] for model in (a, b))
                results[split][f"{a} - {b}"] = paired_contrast(lhs, rhs)
    primary = results["id_test"]["mlp_k20 - ridge_k20"]
    superiority = primary["relative_reduction"] >= 0.05 and primary["ci95_m_s"][1] < 0
    return {"method": "paired trajectory percentile", "seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES,
            "confidence": 0.95, "by_split": results,
            "confirmatory": {"split": "id_test", "k": 20, "contrast": "mlp_k20 - ridge_k20",
                             **primary, "mlp_superiority": superiority}}
