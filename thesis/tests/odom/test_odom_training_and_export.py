"""Acceptance checks for CCR09-03 and its official clean-commit artifacts."""

from hashlib import sha256

import numpy as np
import onnx
import pytest
import torch

from experiments.e4_odom_sim.official import ROOT, _digest, _read_json, _read_npz
from experiments.e4_odom_sim.training import (
    DATASET_SHA256, EVALUATION, EXPORTS, FIXTURE, REAL, SELECTION, TRAINING, Dataset, run_name,
)
from ml.odom.dataset import K_VALUES, SPLITS, build_intervals
from ml.odom.network import IntervalBatch, ResidualOdomNet, assemble_intervals, interval_loss, train
from ml.odom.onnx_export import check_export
from ml.odom.plant import DEFAULT_EXTRINSIC


def test_architecture_and_interval_loss_gradient():
    model = ResidualOdomNet(np.zeros(50), np.ones(50)).double()
    assert [type(layer) for layer in model.layers] == [
        torch.nn.Linear, torch.nn.ReLU, torch.nn.Linear, torch.nn.ReLU, torch.nn.Linear,
    ]
    assert [(layer.in_features, layer.out_features) for layer in model.layers
            if isinstance(layer, torch.nn.Linear)] == [(50, 64), (64, 32), (32, 2)]
    assert sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) == 5410

    rng = torch.Generator().manual_seed(151)
    windows = torch.randn((2, 5, 50), generator=rng, dtype=torch.float64)
    angle = torch.linspace(-0.2, 0.3, 10, dtype=torch.float64).reshape(2, 5)
    c, s = angle.cos(), angle.sin()
    rotation = torch.stack((c, -s, s, c), dim=-1).reshape(2, 5, 2, 2)
    nominal = torch.tensor([[[0.21, 0.0]] * 5, [[0.38, 0.0]] * 5], dtype=torch.float64)
    target = torch.tensor([[0.019, -0.003], [0.030, 0.004]], dtype=torch.float64)
    expected_error = (0.02 * (rotation @ nominal[..., None]).squeeze(-1).sum(dim=1) - target) / 0.1
    batch = IntervalBatch(windows, rotation * 0.2, expected_error)
    loss = interval_loss(model, batch)
    prediction = nominal + model(windows)
    error = (0.02 * (rotation @ prediction[..., None]).squeeze(-1).sum(dim=1) - target) / 0.1
    torch.testing.assert_close(loss, error.square().sum(dim=-1).mean(), atol=1e-14, rtol=0)
    analytic, = torch.autograd.grad(loss, model.layers[0].weight)
    index = tuple(torch.unravel_index(analytic.abs().argmax(), analytic.shape))
    parameter = model.layers[0].weight
    with torch.no_grad():
        original = parameter[index].item()
        parameter[index] = original + 1e-6
        plus = interval_loss(model, batch).item()
        parameter[index] = original - 1e-6
        minus = interval_loss(model, batch).item()
        parameter[index] = original
    assert abs(analytic[index].item()) > 1e-8
    assert analytic[index].item() == pytest.approx((plus - minus) / 2e-6, abs=1e-10)


def test_deterministic_full_fixture_replay():
    dataset = Dataset(ROOT)
    with pytest.raises(ValueError, match="before Validation freeze"):
        dataset.open("observed/id_test/22000000.npz", archive=True)
    intervals = [data for _, _, data, _ in dataset.partition("calibration")]
    norm = _read_json(ROOT, "baselines/norm_k20.json")
    rows = _read_json(ROOT, TRAINING)["runs"]
    assert [(row["k"], row["seed"], row["updates"]) for row in rows] == [
        (k, seed, 4000) for k in (5, 10, 20) for seed in range(5)
    ]
    assert sum(row["updates"] for row in rows) == 60000
    for row in rows:
        path = ROOT / row["schedule"]
        assert _digest(path) == row["schedule_sha256"]
        schedule = _read_npz(ROOT, row["schedule"])["interval_indices"]
        count = row["accepted_fitting_intervals"]
        assert schedule.shape == (4000, 64) and schedule.dtype == np.int32
        assert sha256(schedule.astype("<i4").tobytes()).hexdigest() == row["schedule_indices_sha256"]
        rng = np.random.default_rng(row["seed"])
        flat = schedule.ravel()
        for start in range(0, len(flat), count):
            actual = flat[start:start + count]
            np.testing.assert_array_equal(actual, rng.permutation(count)[:len(actual)])
    fixture = next(row for row in rows if (row["k"], row["seed"]) == (20, 0))
    model, schedule, loss = train(assemble_intervals(intervals), norm["mean"], norm["scale"], 0)
    assert loss == fixture["final_batch_loss"]
    assert len(schedule) == 4000
    assert _digest(ROOT / fixture["checkpoint"]) == fixture["checkpoint_sha256"]
    state = _read_npz(ROOT, fixture["checkpoint"])
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(value.numpy(), state[name])


@pytest.fixture(scope="module")
def inference():
    torch.set_num_threads(1)
    models, norms, ridges = {}, {}, {}
    for k in (5, 10, 20):
        norm = _read_json(ROOT, f"baselines/norm_k{k}.json")
        norms[k] = np.asarray(norm["mean"]), np.asarray(norm["scale"])
        ridges[k] = np.array(_read_json(ROOT, f"baselines/ridge_k{k}.json")["beta"]).reshape(51, 2)
        for seed in range(5):
            model = ResidualOdomNet(*norms[k]).eval()
            model.load_state_dict({k: torch.from_numpy(v) for k, v in
                                   _read_npz(ROOT, f"training/{run_name(k, seed)}.npz").items()})
            models[k, seed] = model
    return models, norms, ridges


def test_all_onnx_files_and_parity(inference):
    models, _, _ = inference
    manifest = _read_json(ROOT, EXPORTS)
    assert manifest["fixture"] == FIXTURE == "onnx/mlp_k20_s0.onnx"
    real = np.load(ROOT / REAL, allow_pickle=False)
    assert real.shape == (1200, 50) and real.dtype == np.float32
    assert _digest(ROOT / REAL) == manifest["real_windows_sha256"]
    errors = []
    for (k, seed), model in models.items():
        name = run_name(k, seed)
        export = manifest["exports"][name]
        assert export["fixture"] == ((k, seed) == (20, 0))
        data = (ROOT / export["onnx"]).read_bytes()
        parsed = onnx.load_model_from_string(data)
        assert [x.version for x in parsed.opset_import] == [17]
        assert not any(t.external_data or t.data_location for t in parsed.graph.initializer)
        onnx.checker.check_model(parsed, full_check=True)
        assert sha256(data).hexdigest() == export["onnx_sha256"]
        assert _digest(ROOT / export["sidecar"]) == export["sidecar_sha256"]
        assert _digest(ROOT / export["edge_windows"]) == export["edge_windows_sha256"]
        edges = np.load(ROOT / export["edge_windows"], allow_pickle=False)
        actual = check_export(data, model, real, edges)
        assert actual == export["max_abs_errors"]
        errors.extend(actual.values())
    assert len(manifest["exports"]) == 15
    assert max(errors) == manifest["max_abs_error"] <= 1e-5


def _velocity_matrix(ticks, inference):
    models, norms, ridges = inference
    result = {"nominal": ticks.nominal}
    raw = ticks.windows[ticks.window_valid]
    for k in (5, 10, 20):
        mean, scale = norms[k]
        design = np.c_[(raw - mean) / scale, np.ones(len(raw))]
        estimate = ticks.nominal.copy()
        estimate[ticks.window_valid] += design @ ridges[k]
        result[f"ridge_k{k}"] = estimate
        for seed in range(5):
            estimate = ticks.nominal.copy()
            estimate[ticks.window_valid] += models[k, seed].residual(raw)
            result[run_name(k, seed)] = estimate
    return result


def _complex(xy):
    return xy[..., 0] + 1j * xy[..., 1]


def _rmse(values):
    return np.sqrt(np.mean(np.abs(values)**2))


def _reference_check(observed, intervals, state, velocities, expected):
    ticks = intervals.ticks
    scan = observed["scan_pose"]
    r = complex(*DEFAULT_EXTRINSIC[:2])
    yaw_lidar = scan[:, 2] - DEFAULT_EXTRINSIC[2]
    pose_lidar = _complex(scan[:, :2]) - np.exp(1j * yaw_lidar) * r
    state = state[::2]
    yaw_latent, pose_latent = state[:, 2], _complex(state[:, :2])
    velocity_latent = state[:, 3] * (1 + 1j * np.tan(state[:, 6]))
    accepted = intervals.scheduled_index[intervals.reasons == 0]
    starts, ends = 5 * accepted, 5 * (accepted + 1)
    contributing = starts[:, None] + np.arange(1, 6)
    assert accepted.tolist() == expected["accepted_scheduled_scan_indices"]

    steady, stationary = [], []
    for start in starts:
        spans = [observed["command"][tick - 50:tick] for tick in range(start + 1, start + 6)]
        is_steady = all(np.ptp(history, axis=0).max() <= 0.01 for history in spans)
        steady.append(is_steady)
        stationary.append(is_steady and all(max(history[:, 0]) <= 0.01 for history in spans))
    steady, stationary = np.asarray(steady), np.asarray(stationary)
    assert (sum(steady), sum(~steady), sum(stationary)) == (
        expected["steady_count"], expected["transient_count"], expected["stationary_count"],
    )

    drift_start = 50 + 500 * np.arange(6)
    drift_end = drift_start + 500
    drift_ticks = drift_start[:, None] + np.arange(1, 501)
    pairs = np.c_[drift_start, drift_end] // 5
    eligible = (~observed["scan_lost"][pairs].any(axis=1)
                & (observed["scan_score"][pairs] >= .70).all(axis=1)
                & np.isfinite(pose_lidar[pairs]).all(axis=1)
                & np.isfinite(ticks.yaw[drift_start]) & np.isfinite(ticks.yaw[drift_ticks]).all(axis=1)
                & ticks.window_valid[drift_ticks].all(axis=1))
    assert eligible.tolist() == expected["eligible_drift_windows"]

    def error(v, imu_yaw, start, ids, reference, reference_yaw, left, right):
        predicted = 0.02 * np.sum(v[ids] * np.exp(1j * (imu_yaw[ids] - imu_yaw[start, None])), axis=1)
        target = (reference[right] - reference[left]) * np.exp(-1j * reference_yaw[left])
        return predicted - target

    for name, xy in velocities.items():
        v = _complex(xy)
        li = error(v, ticks.yaw, starts, contributing, pose_lidar, yaw_lidar, accepted, accepted + 1) / 0.1
        latent = error(v, yaw_latent, starts, contributing, pose_latent, yaw_latent, starts, ends) / 0.1
        point = v[contributing] - velocity_latent[contributing]
        row = expected["models"][name]
        for field, selected in {"total": li, "longitudinal": li.real, "lateral": li.imag,
                                "steady": li[steady], "transient": li[~steady], "stationary": li[stationary]}.items():
            value = row["rmse_m_s"][field]
            if len(selected):
                assert value == pytest.approx(_rmse(selected), abs=1e-13)
            else:
                assert value is None
        for field, selected in {"interval": latent, "pointwise_total": point,
                                "pointwise_longitudinal": point.real, "pointwise_lateral": point.imag}.items():
            assert row["latent_rmse_m_s"][field] == pytest.approx(_rmse(selected), abs=1e-13)
        left, right, samples = drift_start[eligible], drift_end[eligible], drift_ticks[eligible]
        observed_drift = error(v, ticks.yaw, left, samples, pose_lidar, yaw_lidar, left // 5, right // 5)
        latent_drift = error(v, yaw_latent, left, samples, pose_latent, yaw_latent, left, right)
        for field, residual in (("drift", observed_drift), ("latent_drift", latent_drift)):
            values = np.asarray(row[field]["by_window_m"], dtype=float)
            np.testing.assert_array_equal(np.isfinite(values), eligible)
            np.testing.assert_allclose(values[eligible], np.abs(residual), atol=1e-13, rtol=0)
            if eligible.any():
                assert row[field]["mean_m"] == pytest.approx(np.abs(residual).mean(), abs=1e-13)
            else:
                assert row[field]["mean_m"] is None


def _check_seed_and_split_aggregation(split):
    rows = split["trajectories"]
    for row in rows:
        for k in (5, 10, 20):
            scores = row["models"][f"mlp_k{k}"]
            members = [row["models"][run_name(k, seed)] for seed in range(5)]
            for section in ("rmse_m_s", "latent_rmse_m_s"):
                for field, actual in scores[section].items():
                    sample = [member[section][field] for member in members if member[section][field] is not None]
                    assert actual == (pytest.approx(np.mean(sample), abs=1e-13) if sample else None)
            for section in ("drift", "latent_drift"):
                for index, value in enumerate(scores[section]["by_window_m"]):
                    if value is not None:
                        assert value == pytest.approx(np.mean(
                            [member[section]["by_window_m"][index] for member in members]), abs=1e-13)
    for name, summary in split["summary"].items():
        assert summary["trajectory_count"] == len(rows)
        subset = [row["models"][name] for row in rows]
        for section in ("rmse_m_s", "latent_rmse_m_s"):
            for field, value in summary[section].items():
                sample = [score[section][field] for score in subset if score[section][field] is not None]
                assert value == (pytest.approx(np.mean(sample), abs=1e-13) if sample else None)
        for section in ("drift", "latent_drift"):
            window = [v for score in subset for v in score[section]["by_window_m"] if v is not None]
            statistic = summary[section]
            assert statistic["count"] == len(window)
            assert statistic["mean_m"] == pytest.approx(np.mean(window), abs=1e-13)
            assert statistic["p95_m"] == pytest.approx(np.quantile(window, .95), abs=1e-13)
            assert statistic["median_m"] == pytest.approx(np.quantile(window, .5), abs=1e-13)
            per_trajectory = [score[section]["mean_m"] for score in subset if score[section]["mean_m"] is not None]
            assert statistic["mean_trajectory_m"] == pytest.approx(np.mean(per_trajectory), abs=1e-13)


def _check_validation(selection, split):
    assert selection["partition"] == "validation"
    rows = split["trajectories"]
    for row in rows:
        for model, result in row["models"].items():
            assert result["rmse_m_s"]["total"] == selection["trajectory_rmse_m_s"][str(row["seed"])][model]
    for k in K_VALUES:
        nominal = split["summary"]["nominal"]["rmse_m_s"]["total"]
        mlp = split["summary"][f"mlp_k{k}"]["rmse_m_s"]["total"]
        ridge = split["summary"][f"ridge_k{k}"]["rmse_m_s"]["total"]
        chosen = "nominal"
        if ridge < nominal:
            chosen = f"ridge_k{k}"
        if mlp < nominal and 0.95 * ridge >= mlp:
            chosen = f"mlp_k{k}"
        decision = selection["decision"]["per_k"][str(k)]
        assert decision["winner"] == chosen
        assert decision["mean_trajectory_rmse_m_s"] == {"nominal": nominal, f"mlp_k{k}": mlp, f"ridge_k{k}": ridge}
    assert selection["decision"]["overall_candidate"] == selection["decision"]["per_k"]["20"]["winner"]


def _check_bootstrap(record):
    contrasts = record["contrasts"]
    assert (contrasts["seed"], contrasts["resamples"], contrasts["confidence"]) == (24000000, 10000, 0.95)
    for split, data in record["splits"].items():
        rows = data["trajectories"]
        sample = np.random.default_rng(24000000).choice(len(rows), size=(10000, len(rows)), replace=True)
        expected_names = {item for k in K_VALUES for item in
                          (f"mlp_k{k} - ridge_k{k}", f"mlp_k{k} - nominal", f"ridge_k{k} - nominal")}
        assert set(contrasts["by_split"][split]) == expected_names
        for label, logged in contrasts["by_split"][split].items():
            a, b = label.split(" - ")
            lhs = np.array([row["models"][a]["rmse_m_s"]["total"] for row in rows])
            rhs = np.array([row["models"][b]["rmse_m_s"]["total"] for row in rows])
            delta = lhs - rhs
            np.testing.assert_array_equal(delta, logged["trajectory_differences_m_s"])
            assert logged["difference_m_s"] == pytest.approx(delta.mean(), abs=1e-14)
            empirical = np.sort(delta[sample].mean(axis=-1))
            ranks = (len(empirical) - 1) * np.array([.025, .975])
            bounds = np.interp(ranks, np.arange(len(empirical)), empirical)
            np.testing.assert_allclose(bounds, logged["ci95_m_s"], atol=1e-14, rtol=0)
            assert logged["relative_reduction"] == pytest.approx(1 - lhs.mean() / rhs.mean(), abs=1e-14)
    primary = contrasts["confirmatory"]
    assert (primary["split"], primary["k"], primary["contrast"]) == ("id_test", 20, "mlp_k20 - ridge_k20")
    assert all(primary[k] == v for k, v in contrasts["by_split"]["id_test"][primary["contrast"]].items())
    assert primary["mlp_superiority"] == (primary["relative_reduction"] >= .05 and primary["ci95_m_s"][1] < 0)


def test_independent_metrics_bootstrap_and_frozen_dataset(inference):
    manifest = _read_json(ROOT, "manifest.json")
    record = _read_json(ROOT, EVALUATION)
    selection = _read_json(ROOT, SELECTION)
    assert _digest(ROOT / SELECTION) == record["validation_selection_sha256"]
    assert _digest(ROOT / TRAINING) == record["training_manifest_sha256"] == selection["training_manifest_sha256"]
    assert _digest(ROOT / "manifest.json") == DATASET_SHA256
    assert record["drift_window_start_s"] == [0, 10, 20, 30, 40, 50]

    real = np.load(ROOT / REAL, allow_pickle=False)
    window_index = []
    for split in ("validation", "id_test", "ood_test"):
        split_record = record["splits"][split]
        for seed, dataset_row, output in zip(SPLITS[split], manifest["trajectories"][split],
                                             split_record["trajectories"], strict=True):
            assert seed == dataset_row["seed"] == output["seed"]
            observed = _read_npz(ROOT, dataset_row["observed"])
            latent = _read_npz(ROOT, dataset_row["latent"])
            intervals = build_intervals(observed)
            _reference_check(observed, intervals, latent["state"],
                             _velocity_matrix(intervals.ticks, inference), output)
            if split != "validation":
                valid = np.flatnonzero(intervals.ticks.window_valid[51:]) + 51
                indices = valid[np.linspace(0, len(valid) - 1, 20, dtype=int)]
                offset = 20 * len(window_index)
                np.testing.assert_array_equal(real[offset: offset + 20], intervals.ticks.windows[indices].astype("f4"))
                window_index.append({"split": split, "seed": seed, "tick_indices": indices.tolist()})
        _check_seed_and_split_aggregation(split_record)
        if split == "validation":
            _check_validation(selection, split_record)
    assert window_index == _read_json(ROOT, EXPORTS)["sample_index"]
    _check_bootstrap(record)
    assert _digest(ROOT / "manifest.json") == DATASET_SHA256
    assert {name: _digest(ROOT / name) for name in manifest["artifacts"]} == manifest["artifacts"]
