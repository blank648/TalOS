"""Publish the E4-SIM report and figure pairs from the immutable run records."""

from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np

from ml.odom.dataset import K_VALUES, SCHEMA_VERSION, SPLITS, build_intervals, coverage, excitation_samples
from ml.odom.evaluation import LABEL, contrasts, seed_average, split_summary, validation_decision
from ml.odom.network import SEEDS
from ml.odom.ridge import select_lambda

from .figures import FIGURES, LEGEND, MODELS, NAMES, TESTS, render_figures
from .official import _aggregate, _digest, _json_bytes, _read_json, _read_npz, _require, _summarize
from .training import EVALUATION, EXPORTS, SELECTION, TRAINING


RESULTS = Path("thesis/results/e4_odom_sim")
COORDINATOR = "Prof. dr. Radu Tudor Ionescu"
MODEL_NAMES = dict(zip(MODELS, LEGEND, strict=True))
MODELS_ALL = ("nominal", *(f"{model}_k{k}" for k in K_VALUES for model in ("ridge", "mlp")))
FIGURE_FILES = {f"{name}.{ext}" for name in FIGURES for ext in ("png", "pdf")}
INVENTORY = FIGURE_FILES | {"report.md", "summary.json"}


def _coverage(root, dataset):
    by_split, values, excitation = {}, {}, {}
    for split, seeds in SPLITS.items():
        rows = dataset["trajectories"][split]
        samples = []
        _require([row["seed"] for row in rows] == list(seeds), f"Invalid trajectory identities in {split}")
        for row in rows:
            recomputed = coverage(build_intervals(_read_npz(root, row["observed"])))
            _require(recomputed == row["coverage"], f"Reference coverage differs for {row['seed']}")
            samples.append(excitation_samples(_read_npz(root, row["latent"]), row["parameters"]))
        by_split[split] = {str(row["seed"]): row["coverage"] for row in rows}
        values[split] = samples
        excitation[split] = _summarize(samples)
    totals = {split: _aggregate(rows) for split, rows in dataset["trajectories"].items()}
    _require(totals == dataset["coverage"], "Reference coverage totals differ from the run record")
    domains = {"id": _summarize(values["calibration"] + values["validation"] + values["id_test"]),
               "ood": excitation["ood_test"]}
    _require({"by_domain": domains, "by_split": excitation} == dataset["lateral_excitation_secondary"],
             "Lateral excitation differs from the run record")
    control = dataset["control"]
    _require(coverage(build_intervals(_read_npz(root, control["observed"]))) == control["coverage"],
             "Matched-plant control coverage differs from the run record")
    return {"by_split": totals, "by_trajectory": by_split, "matched_control": control["coverage"]}


def _evaluation(evaluation, selection, counts):
    validated = selection["trajectory_rmse_m_s"]
    means = {model: float(np.mean([row[model] for row in validated.values()]))
             for model in next(iter(validated.values()))}
    _require(validation_decision(means) == selection["decision"], "Validation selection differs from trajectory RMSE")
    for split, records in evaluation["splits"].items():
        rows = records["trajectories"]
        _require([row["seed"] for row in rows] == list(SPLITS[split]), f"Evaluation trajectory identities differ for {split}")
        for row in rows:
            identity = str(row["seed"])
            denominator = counts["by_trajectory"][split][identity]
            _require(len(row["accepted_scheduled_scan_indices"]) == denominator["accepted"]
                     and row["steady_count"] == denominator["steady_accepted"]
                     and row["transient_count"] == denominator["transient_accepted"]
                     and 0 <= row["stationary_count"] <= row["steady_count"],
                     f"Accepted and classified interval counts differ for {identity}")
            for k in K_VALUES:
                models = row["models"]
                replay = seed_average([models[f"mlp_k{k}_s{seed}"] for seed in SEEDS])
                _require(models[f"mlp_k{k}"] == replay, f"MLP seed averages differ for {identity}, K={k}")
            for model in row["models"].values():
                for group in ("drift", "latent_drift"):
                    _require([value is not None for value in model[group]["by_window_m"]]
                             == row["eligible_drift_windows"], f"Drift eligibility differs for {identity}")
            if split == "validation":
                _require({model: result["rmse_m_s"]["total"] for model, result in row["models"].items()}
                         == validated[identity], f"Validation scores differ for {identity}")
        _require(split_summary(rows) == records["summary"], f"Aggregate metrics and drift denominators differ for {split}")
    results = contrasts(evaluation["splits"])
    _require(results == evaluation["contrasts"], "Paired bootstrap intervals or superiority decision differ")
    return results


def _ridge(root):
    fitted = {}
    for k in K_VALUES:
        row = _read_json(root, f"baselines/ridge_k{k}.json")
        grid = row["validation_grid"]
        strength = select_lambda([run["interval_rmse_m_s"] for run in grid], [run["lambda"] for run in grid])
        _require(strength == row["lambda"], f"Ridge Validation regularization differs for K={k}")
        fitted[str(k)] = {name: row[name] for name in
                          ("lambda", "fitting_intervals", "fitting_seeds", "normalization_sha256", "validation_grid")}
    return fitted


def build_summary(root, provenance, ros, disclosures):
    """Assemble the publication and verify comparisons against per-trajectory data."""
    dataset = _read_json(root, "manifest.json")
    training = _read_json(root, TRAINING)
    selection = _read_json(root, SELECTION)
    evaluation = _read_json(root, EVALUATION)
    exports = _read_json(root, EXPORTS)
    counts = _coverage(root, dataset)
    results = _evaluation(evaluation, selection, counts)
    simulation = {
        "selection": selection, "splits": evaluation["splits"], "contrasts": results,
        "drift_window_start_s": evaluation["drift_window_start_s"], "coverage": counts,
        "split_definition": dataset["split_definition"],
        "lateral_excitation_secondary": dataset["lateral_excitation_secondary"],
        "ridge": _ridge(root),
        "mlp_training": {"plan": training["plan"], "runs": training["runs"], "exports": exports},
    }
    return {
        "schema": "ccr09-05/1", "label": LABEL, "sole_thesis_coordinator": COORDINATOR,
        "execution_commit": provenance["publication"]["execution_commit"],
        "simulation": simulation, "ros2_integration": ros,
        "semester_2_hardware": {
            "status": "future_validation", "physical_trajectories_evaluated": 0, "schema": SCHEMA_VERSION,
            "adapter": "thesis/ml/odom/rosbag.py", "storage": "ROS 2 Humble SQLite3 and plain CDR1",
            "stamp_policy": "Header acquisition times, SQLite receive times and an explicit acquisition clock",
            "reference_policy": "Independent LiDAR scan matching, exact stamp association and no missing-scan bridging",
            "imu_2": {"strict_pair_loss_limit": 0.01, "gate_requires_less_than_limit": True},
        },
        "required_disclosures": list(disclosures),
        "provenance": provenance | {
            "dataset": dataset["provenance"], "training": training["provenance"],
            "split_sha256": dataset["split_sha256"],
            "plot_runtime": {"matplotlib": mpl.__version__, "numpy": np.__version__},
        },
        "figures": {name: {"title": title, "label": LABEL, "png": f"{name}.png", "pdf": f"{name}.pdf"}
                    for name, title in FIGURES.items()},
    }


def _table(title, headers, rows):
    return [f"**{title}**", "", LABEL, "", "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def _num(value):
    return format(value, ".6f") if value is not None else "Unavailable"


def _model_name(name):
    if name == "nominal":
        return "Nominal (K = 0)"
    mode, size = name.split("_k")
    return f"{'Ridge' if mode == 'ridge' else 'MLP'} (K = {size})"


def _simulation(summary):
    sim = summary["simulation"]
    decision = sim["selection"]["decision"]
    summaries = {split: row["summary"] for split, row in sim["splits"].items()}
    split_names = ("validation", *TESTS)
    primary = sim["contrasts"]["confirmatory"]
    ood = sim["contrasts"]["by_split"]["ood_test"]["mlp_k20 - ridge_k20"]
    id_small = sim["contrasts"]["by_split"]["id_test"]
    small = [id_small[f"mlp_k{k} - ridge_k{k}"]["relative_reduction"] for k in (5, 10)]
    low, high = primary["ci95_m_s"]
    ood_low, ood_high = ood["ci95_m_s"]
    best = decision["descriptive_best"]
    cause = (
        f"At K = 20, Validation provisionally selected {_model_name(decision['overall_candidate'])}. "
        "MLP had to reduce Validation RMSE by at least 5% relative to Ridge to displace it. "
        f"{_model_name(best['model'])} had the lowest descriptive Validation RMSE across sizes "
        f"({_num(best['mean_trajectory_rmse_m_s'])} m/s)."
    )
    text = [
        "## Simulation results", "",
        "The experiment used 90 synthetic trajectories with one second of warm-up and 60 scored seconds each. "
        "Calibration was nested at K = 5, 10 and 20. Whole trajectories were assigned to Calibration, Validation, "
        "ID test or OOD test before fitting. The noise-free matched VEH-1 control was evaluated separately.", "",
        "The primary metric is reference-interval displacement error divided by interval duration, combined as "
        "RMSE within each trajectory and averaged equally across trajectories in a split. MLP scores average "
        "seeds 0–4 within a trajectory. Quality and validity masks are shared across estimators.", "",
        cause, "",
        f"The sole confirmatory ID K = 20 contrast was inconclusive. MLP minus Ridge was "
        f"{primary['difference_m_s']:+.8f} m/s (paired 95% CI [{low:+.8f}, {high:+.8f}] m/s, "
        f"relative reduction {primary['relative_reduction']:.2%}). The 5% reduction and strictly negative "
        "upper confidence bound were both required. The bootstrap used 10,000 paired trajectory resamples with seed 24000000.", "",
        f"Ridge had a descriptive small-K advantage on ID test. MLP RMSE was {-small[0]:.2%} and {-small[1]:.2%} "
        "higher than Ridge at K = 5 and K = 10, respectively.", "",
        f"For the synthetic OOD shift, MLP at K = 20 reduced RMSE by {ood['relative_reduction']:.2%} "
        f"relative to Ridge (difference {ood['difference_m_s']:+.8f} m/s, descriptive paired 95% CI "
        f"[{ood_low:+.8f}, {ood_high:+.8f}] m/s). All OOD comparisons and other secondary results are descriptive.", "",
        *_table("Mean trajectory interval RMSE (m/s)", ["Estimator", *[NAMES[s] for s in split_names]],
                [(_model_name(model), *[_num(summaries[s][model]["rmse_m_s"]["total"]) for s in split_names])
                 for model in MODELS_ALL]),
        *_table("Ridge regularization selected on Validation", ["K", "Lambda", "Accepted fitting intervals"],
                [(k, sim["ridge"][str(k)]["lambda"], sim["ridge"][str(k)]["fitting_intervals"]) for k in K_VALUES]),
    ]
    text += _table(
        "K = 20 regime and directional metrics (m/s)", ["Split", "Estimator", "Longitudinal", "Lateral", "Steady",
        "Transient", "Stationary"],
        [(NAMES[split], MODEL_NAMES[model], *(_num(summaries[split][model]["rmse_m_s"][kind]) for kind in
          ("longitudinal", "lateral", "steady", "transient", "stationary"))) for split in TESTS for model in MODELS],
    )
    text += [
        "Steady intervals contain only ticks whose preceding 1.00 s of applied commands meet the preregistered "
        "speed and steering thresholds. Stationary intervals are a subset of steady intervals. Drift uses six "
        "scheduled windows per trajectory starting at 0, 10, 20, 30, 40 and 50 s. Eligible windows have valid endpoints "
        "and contributing windows, and integration continues through intermediate scan dropouts.", "",
    ]
    text += _table(
        "K = 20 ten-second drift (m)", ["Split", "Estimator", "Eligible windows", "Mean", "Median", "p95",
                                       "Latent mean (secondary)", "Latent median", "Latent p95"],
        [(NAMES[split], MODEL_NAMES[model], summaries[split][model]["drift"]["count"],
          *(_num(summaries[split][model][group][field]) for group in ("drift", "latent_drift")
            for field in ("mean_m", "median_m", "p95_m"))) for split in split_names for model in MODELS],
    )
    coverage = sim["coverage"]
    text += _table(
        "Scheduled LiDAR interval coverage", ["Split", "Scheduled", "Accepted", "Rejected", "Missing endpoint",
                                               "Low score", "Steady accepted", "Transient accepted", "Stationary accepted"],
        [(NAMES[split], row["scheduled"], row["accepted"], row["rejected"], row["reasons"]["missing_scan"],
          row["reasons"]["low_score"], row["steady_accepted"], row["transient_accepted"],
          sum(item["stationary_count"] for item in sim["splits"][split]["trajectories"])
          if split in sim["splits"] else "—") for split, row in
         ((s, coverage["by_split"][s]) for s in ("calibration", *split_names))],
    )
    control = coverage["matched_control"]
    text += [
        f"The matched control accepted {control['accepted']} of {control['scheduled']} scheduled intervals. "
        "Rejection reason counts can overlap. The machine-readable summary records all rejection reasons, "
        "per-trajectory denominators, eligible drift windows, and secondary latent diagnostics.", "",
        "Realized lateral excitation was mild. The ideal kinematic demand used a small fraction of the defined "
        "friction scale even in the OOD domain. These latent measurements describe the simulated trajectories.", "",
    ]
    excitation = sim["lateral_excitation_secondary"]["by_domain"]
    text += _table(
        "Realized lateral excitation (secondary)", ["Domain", "100 Hz scored samples", "Variable", "RMS",
                                                     "Median", "p95", "p99", "Maximum"],
        [(name.upper(), row["samples"], field, *(_num(row[key][stat]) for stat in ("rms", "median", "p95", "p99", "max")))
         for name, row in ((domain, excitation[domain]) for domain in ("id", "ood"))
         for key, field in (("abs_body_a_y_m_s2", "Absolute lateral acceleration (m/s²)"),
                            ("abs_v_y_m_s", "Absolute lateral velocity (m/s)"),
                            ("abs_a0_over_mu_g", "Absolute demand / friction scale"))],
    )
    return text


def _integration(summary):
    ros = summary["ros2_integration"]
    runtime = ros["runtime"]
    timing = ros["timing"]
    tests = ros["colcon"]
    exports = summary["simulation"]["mlp_training"]["exports"]
    parity = max(value for row in ros["parity"]["modes"].values() for value in row.values())
    text = [
        "## ROS 2 integration measurements", "",
        f"The recorded integration used ROS 2 {runtime['ros_distro'].title()}, {runtime['os']}, "
        f"{runtime['architecture']}, a {runtime['build_type']} build, and ONNX Runtime {runtime['onnxruntime']}. "
        f"Colcon passed all {tests['all']['tests']} tests, including {tests['historical_tests']} historical tests "
        f"and {tests['odom']['tests']} estimator tests, with zero errors, failures or skips. "
        f"The unchanged smoke check passed at {ros['smoke']['obs_hz']:.2f} Hz. "
        "The live MLP chain observed a single authoritative odometry publisher, matching observation twist, "
        "and applied-command feedback.", "",
        f"The maximum ONNX export parity error across 15 models was {exports['max_abs_error']:.3g}. "
        f"The maximum ROS parity error across residual, twist and pose checks was {parity:.3g}. "
        f"Timing used {timing['warm_up']:,} warm-up ticks and {timing['timed_ticks']:,} timed ticks per mode. "
        "The measured p99 was below 1 ms in every mode, with no deadline misses above 20 ms.", "",
    ]
    return text + _table(
        "ROS 2 per-tick latency (ms)", ["Mode", "Median", "p95", "p99", "Maximum", "Misses >20 ms", "Maximum <1 ms"],
        [(mode, *(_num(row[field] / 1e6) for field in ("median_ns", "p95_ns", "p99_ns", "max_ns")),
          row["misses_over_20_ms"], "Yes" if row["strict_max_below_1_ms"] else "No")
         for mode, row in ((m.title(), timing["modes"][m]) for m in ("nominal", "ridge", "mlp"))],
    )


def render_report(summary):
    provenance = summary["provenance"]
    published = provenance["publication"]
    records = provenance["run_artifact_sha256"]
    text = [
        "# E4-SIM residual odometry", "", summary["label"], "",
        f"**Sole thesis coordinator**  {summary['sole_thesis_coordinator']}", "",
        "E4-SIM addresses the pre-hardware simulation component of RQ3. It tests agreement with independently "
        "generated simulated LiDAR odometry for a nominal estimator, interval-fitted Ridge, and ResidualOdomNet (MLP).",
        "", *_simulation(summary), *_integration(summary),
        "## Future Semester 2 hardware validation", "",
        "The ODOM-1 adapter reads finalized ROS 2 Humble SQLite3 recordings with no ROS runtime. It records "
        "header acquisition and SQLite receipt timestamps, joins scans to independent LiDAR poses and quality, "
        "and rejects missing or ambiguous reference data. It applies measured static extrinsics for sensor-origin "
        "poses or bypasses compensation for body-origin poses. The interval operator weights each contributing "
        "tick by its intersection with the scan interval. The prospective IMU-2 gate requires strictly less "
        "than 1% loss of expected paired packets.", "",
        "The adapter was verified with synthetic bags and irregular timestamps. Physical validation still depends "
        "on verified clocks, axes, measured extrinsics and independent reference quality, followed by a prospective "
        "whole-trajectory protocol. Hardware evidence will determine the E5 estimator.", "",
        "## Figures", "",
    ]
    descriptions = {
        "calibration_curve": "Validation RMSE across nested calibration sizes. Nominal uses no calibration.",
        "steady_transient": "K = 20 comparison using the preregistered motion classification.",
        "drift_10s": "K = 20 endpoint errors against the noisy LiDAR reference for eligible windows.",
        "ood_transfer": "The sole confirmatory contrast is ID at K = 20. The other intervals are descriptive.",
        "reference_rejection": "Counts for missing endpoints and low scores can overlap.",
        "latency": "Recorded ROS 2 integration timing. The vertical scale is logarithmic.",
    }
    for name in FIGURES:
        figure = summary["figures"][name]
        text.extend([f"### {figure['title']}", "", LABEL, "",
                     f"![{figure['title']}. {LABEL}]({figure['png']})", "",
                     f"{descriptions[name]} [Download PDF]({figure['pdf']})", ""])
    text.extend([
        "## Provenance and reproducibility", "",
        f"The report was generated on clean execution commit `{published['execution_commit']}`. "
        "The publication reuses the audited dataset, frozen Validation selection, held-out evaluation and ROS 2 "
        "integration records. No model was refitted for publication.", "",
        f"- Registration base `{published['base_commit']}`",
        f"- Preregistration commit `{published['prereg_commit']}`",
        f"- Registry commit `{published['registry_commit']}`",
        f"- Preregistration SHA-256 `{published['prereg_sha256']}`",
        f"- Dataset execution commit `{provenance['dataset']['execution_commit']}`",
        f"- Training execution commit `{provenance['training']['execution_commit']}`",
        f"- ROS integration execution commit `{summary['ros2_integration']['execution_commit']}`",
        f"- Split definition SHA-256 `{provenance['split_sha256']}`",
        f"- Machine-readable summary SHA-256 `{sha256(_json_bytes(summary)).hexdigest()}`",
        "",
    ])
    text += _table("Primary run records and SHA-256 digests", ["Path under `thesis/runs/e4_odom_sim/`", "SHA-256"],
                   [(f"`{name}`", f"`{records[name]}`") for name in
                    ("manifest.json", TRAINING, SELECTION, EVALUATION, "training/receipt.json", EXPORTS, "ros/g9.json")])
    text += [
        "The summary contains the full SHA-256 inventories for publication source, observed and latent archives, "
        "normalization artifacts, schedules, model exports, ROS evidence and all figure files. It also includes "
        "the historical DoD receipt commits, software versions and split definition.", "",
        "- [Machine-readable summary](summary.json)",
        "- [Frozen preregistration](../../experiments/e4_odom_sim/prereg_ccr09.md)",
        "- [Reproduction and adapter instructions](../../experiments/e4_odom_sim/README.md)", "",
        "## Required disclosures", "",
    ]
    for paragraph in summary["required_disclosures"]:
        text.extend([paragraph, ""])
    return "\n".join(text)


def check_report_links(report, directory, repo):
    """Resolve document and figure links locally and reject escaped or missing paths."""
    links = re.findall(r"!?\[[^\]\n]+\]\(([^)\n]+)\)", report)
    _require(FIGURE_FILES <= set(links), "A published figure lacks a relative link")
    for link in links:
        relative = Path(link)
        target = (directory / relative).resolve()
        _require(not relative.is_absolute() and target.is_relative_to(repo) and target.is_file(),
                 f"Missing or invalid relative report link {link}")
    return len(links)


def main():
    from tools.dod import CCR09_DISCLOSURES, CCR09_RUN_ROOT, REPO, _ccr09_report_inputs, _ccr09_report_execution, git

    execution = git("rev-parse", "HEAD").decode().strip()
    _ccr09_report_execution(execution)
    destination = REPO / RESULTS
    _require(not destination.exists(), "The report destination already exists")
    provenance, ros = _ccr09_report_inputs(execution)
    summary = build_summary(CCR09_RUN_ROOT, provenance, ros, CCR09_DISCLOSURES)
    with TemporaryDirectory(prefix="ccr09-publication-", dir=destination.parent) as temp:
        staging = Path(temp) / destination.name
        staging.mkdir()
        render_figures(staging, summary["simulation"], summary["ros2_integration"])
        summary["provenance"]["figure_sha256"] = {name: _digest(staging / name) for name in sorted(FIGURE_FILES)}
        (staging / "summary.json").write_bytes(_json_bytes(summary))
        (staging / "report.md").write_text(render_report(summary), encoding="utf-8")
        staging.rename(destination)
    print(f"Published {len(FIGURES)} PNG/PDF figure pairs, report.md and summary.json from {execution}.")


if __name__ == "__main__":
    main()
