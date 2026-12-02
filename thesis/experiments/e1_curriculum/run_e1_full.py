"""Run the preregistered D1 E1-full and heldout_n10 evaluations."""

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
from itertools import product
import json
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch

from ml.curriculum.batches import build_batch_plans
from ml.dataset.filter_d1 import load_config as load_d1_config
from ml.dataset.schema import file_sha256, load_config, verify_dataset
from ml.eval.rollout import (
    AdmittedScenario,
    EpisodeMetrics,
    evaluate_policy,
    select_admitted_scenarios,
    select_e1_baseline_scenarios,
)
from ml.models.policy import load_norm
from ml.train_bc import REGIMES, replay_boundary_model, train_bc
from sim2d.scenario import sample_scenario
from sim2d.sim import Status

from .run_ccr04 import (
    CAPS, CHECKPOINTS, PHASE1, PREREG, SEEDS, THESIS, U,
    evaluation_source, read_json, source_signature,
)


DATASET = THESIS / "data/d1"
FACTORIAL = THESIS / "results/ccr04_d1/summary.json"
RESULTS = THESIS / "results/e1_full"
RUNS = THESIS / "runs/e1_full"
E1_SPLIT = "rollout_eval"
E2_SPLIT = "heldout_n10"
EVAL_UPDATES = tuple(sorted((*CHECKPOINTS, PHASE1)))
GROUPS = ("2", "5", "overall")
OUTCOMES = ("success", "collisions", "deadlock", "timeout", "normalized_time")
CACHE_VERSION = 1


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=RUNS, delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def cached(path: Path, signature: dict, produce):
    if path.is_file():
        saved = read_json(path)
        if saved["signature"] != signature:
            raise ValueError(f"Evaluation inputs changed for {path}")
        return saved["value"]
    value = produce()
    write_json(path, dict(signature=signature, value=value))
    return value


def scenario_lot(split: str, signature: dict):
    def select():
        print(f"Selecting {split} scenarios", flush=True)
        if split == E1_SPLIT:
            selected = select_e1_baseline_scenarios()
        else:
            selected = select_admitted_scenarios(10, 80, split=E2_SPLIT, allow_heldout_n10=True)
        return [asdict(item.expert) for item in selected]

    path = RUNS / f"{split}_scenarios.json"
    episodes = cached(path, signature, select)
    counts = {2: 50, 5: 50} if split == E1_SPLIT else {10: 80}
    if (Counter(row["n_agents"] for row in episodes) != counts
            or len({row["seed"] for row in episodes}) != len(episodes)):
        raise ValueError(f"Unexpected scenario inventory for {split}")
    scenarios = tuple(
        AdmittedScenario(
            sample_scenario(row["seed"], row["n_agents"]),
            EpisodeMetrics(**dict(row, outcomes=tuple(
                (agent, Status(status)) for agent, status in row["outcomes"]
            ))),
        )
        for row in episodes
    )
    lot = [
        dict(n_agents=row["n_agents"], seed=row["seed"], expert_trajectory_sha256=row["trajectory_sha256"])
        for row in episodes
    ]
    return scenarios, lot, file_sha256(path)


def metrics(report) -> dict:
    return dict(overall=asdict(report.overall),
                by_n={str(n): asdict(row) for n, row in report.by_n.items()})


def evaluate_heldout_expert(scenarios, workers: int) -> dict:
    print(f"Verifying the {E2_SPLIT} expert with {workers} processes", flush=True)
    # Diagnostics trigger an expert replay on the supplied lot in the process pool.
    report = evaluate_policy(scenarios, None, workers=workers, collect_diagnostics=True,
                             split=E2_SPLIT, allow_heldout_n10=True)
    if report.episodes != tuple(item.expert for item in scenarios):
        raise ValueError("The heldout expert replay disagrees with scenario selection")
    return metrics(report)


def fit_or_resume(seed, regime, plan, selected_mask, reused, signature):
    if regime == "Uniform":
        run_dir = THESIS / reused["run_dir"]
        if run_dir != THESIS / f"runs/ccr04_d1/S10/seed_{seed}":
            raise ValueError(f"Unexpected CCR-04 Uniform directory for seed {seed}: {run_dir}")
    else:
        run_dir = RUNS / regime / f"seed_{seed}"
        provenance = RUNS / "training" / regime / f"seed_{seed}.json"
        if provenance.is_file():
            if read_json(provenance) != signature:
                raise ValueError(f"Training inputs changed for {run_dir}")
        else:
            if run_dir.exists():
                raise ValueError(f"Training provenance is missing for {run_dir}")
            write_json(provenance, signature)
        if not run_dir.exists():
            print(f"seed={seed} {regime}: training {U} updates", flush=True)
            train_bc(DATASET, run_dir, regime=regime, seed=seed, masked_obs_indices=selected_mask,
                     max_third_batches=CAPS)

    trained = read_json(run_dir / "summary.json")
    record = dict(seed=seed, regime=regime, masked_obs_indices=selected_mask, U=U,
                  phase1_end_update=PHASE1, omitted_batches=list(plan.omitted_batches),
                  dropped_frames=plan.dropped_frames, batch_sequence_hash=plan.batch_sequence_hash,
                  batch_multiset_hash=plan.batch_multiset_hash)
    checkpoints = {u: run_dir / f"checkpoint_{u:06d}.pt" for u in CHECKPOINTS}
    if (any(trained.get(key) != value for key, value in record.items())
            or trained["checkpoints"] != [dict(update=u, path=path.name) for u, path in checkpoints.items()]
            or set(run_dir.glob("*.pt")) != set(checkpoints.values())
            or any(not path.is_file() or path.stat().st_size == 0 for path in checkpoints.values())):
        raise ValueError(f"Training does not match the preregistered plan in {run_dir}")
    record.update(run_dir=run_dir.relative_to(THESIS).as_posix(), checkpoints=list(CHECKPOINTS))
    if reused is not None and any(reused.get(key) != value for key, value in record.items()):
        raise ValueError(f"Uniform provenance disagrees with CCR-04 for seed {seed}")
    return record, checkpoints


def evaluate_run(record, checkpoints, plan, norm, lots, reused, provenance, workers):
    seed, regime = record["seed"], record["regime"]
    cache_dir = RUNS / "evaluations" / regime / f"seed_{seed}"
    hashes = {u: file_sha256(path) for u, path in checkpoints.items()}
    prefix = {str(u): hashes[u] for u in CHECKPOINTS if u < PHASE1}
    scenarios, _, lot_hash = lots[E1_SPLIT]
    signature = dict(provenance, run=record, scenario_cache_sha256=lot_hash)
    rows = {}

    def evaluate_e1(update: int) -> dict:
        print(f"seed={seed} {regime}: {E1_SPLIT} u={update}", flush=True)
        if update == PHASE1:
            model = replay_boundary_model(
                plan, norm, seed, masked_obs_indices=record["masked_obs_indices"],
                reference_checkpoints=[checkpoints[int(u)] for u in prefix],
            )
            report = evaluate_policy(scenarios, model, norm=norm, workers=workers,
                                     masked_obs_indices=record["masked_obs_indices"])
            return dict(update=update, **metrics(report))
        checkpoint = checkpoints[update]
        report = evaluate_policy(scenarios, checkpoint, workers=workers)
        return dict(update=update, path=checkpoint.relative_to(THESIS).as_posix(), **metrics(report))

    for update in EVAL_UPDATES:
        if update == U and reused is not None:
            (endpoint,) = reused["checkpoint_metrics"]
            if (endpoint["update"], endpoint["path"]) != (U, checkpoints[U].relative_to(THESIS).as_posix()):
                raise ValueError(f"Unexpected CCR-04 Uniform endpoint for seed {seed}")
            rows[update] = {key: endpoint[key] for key in ("update", "path", "overall", "by_n")}
        else:
            checkpoint_hash = prefix if update == PHASE1 else hashes[update]
            rows[update] = cached(
                cache_dir / f"{E1_SPLIT}_{update:06d}.json", dict(signature, checkpoint_sha256=checkpoint_hash),
                lambda: evaluate_e1(update),
            )

    heldout_scenarios, _, heldout_lot_hash = lots[E2_SPLIT]

    def evaluate_e2() -> dict:
        print(f"seed={seed} {regime}: {E2_SPLIT} u={U}", flush=True)
        return metrics(evaluate_policy(heldout_scenarios, checkpoints[U], workers=workers,
                                       split=E2_SPLIT, allow_heldout_n10=True))

    heldout = cached(
        cache_dir / f"{E2_SPLIT}_{U:06d}.json",
        dict(signature, scenario_cache_sha256=heldout_lot_hash, checkpoint_sha256=hashes[U]),
        evaluate_e2,
    )
    return (
        dict(record, checkpoint_metrics=[rows[u] for u in CHECKPOINTS], phase1_boundary=rows[PHASE1]),
        dict(seed=seed, regime=regime, run_dir=record["run_dir"], update=U,
             path=checkpoints[U].relative_to(THESIS).as_posix(), **heldout),
    )


def group_metrics(row: dict, group: str) -> dict:
    return row["overall"] if group == "overall" else row["by_n"][group]


def summarize(runs: list[dict]) -> dict:
    success = {
        (run["regime"], run["seed"], row["update"], group): group_metrics(row, group)["success"]
        for run in runs for row in (*run["checkpoint_metrics"], run["phase1_boundary"]) for group in GROUPS
    }
    indices = np.random.default_rng(0).integers(0, 5, size=(10000, 5))

    def ci95(values: np.ndarray) -> list[float]:
        return np.percentile(values[indices].mean(axis=1), [2.5, 97.5]).tolist()

    curves = {regime: {str(u): {} for u in EVAL_UPDATES} for regime in REGIMES}
    for regime, u, group in product(REGIMES, EVAL_UPDATES, GROUPS):
        values = np.array([success[regime, seed, u, group] for seed in SEEDS])
        curves[regime][str(u)][group] = dict(mean=float(values.mean()), min=float(values.min()),
                                           max=float(values.max()), ci95=ci95(values))
    contrasts = {
        str(u): {f"Curriculum_minus_{ref}": {} for ref in ("Uniform", "Anti")}
        for u in (PHASE1, U)
    }
    for u, ref, group in product((PHASE1, U), ("Uniform", "Anti"), GROUPS):
        deltas = 100 * np.array([success["Curriculum", s, u, group] - success[ref, s, u, group]
                                 for s in SEEDS])
        contrasts[str(u)][f"Curriculum_minus_{ref}"][group] = dict(
            by_seed=dict(zip(map(str, SEEDS), deltas.tolist(), strict=True)),
            mean_pp=float(deltas.mean()), ci95=ci95(deltas),
        )
    return dict(curves, paired_differences_pp=contrasts)


def summarize_heldout(runs: list[dict]) -> dict:
    summary = {}
    for regime in REGIMES:
        rows = [row for row in runs if row["regime"] == regime]
        summary[regime] = {}
        for key in OUTCOMES:
            by_seed = {str(row["seed"]): row["by_n"]["10"][key] for row in rows}
            values = [value for value in by_seed.values() if value is not None]
            summary[regime][key] = dict(by_seed=by_seed, n=len(values),
                                        mean=fmean(values) if values else None,
                                        min=min(values, default=None), max=max(values, default=None))
        summary[regime]["n_paired_success"] = sum(row["by_n"]["10"]["n_paired_success"] for row in rows)
    return summary


def run(workers: int) -> None:
    started = monotonic()
    factorial = read_json(FACTORIAL)
    selected_mask = factorial["selected_d1_masked_obs_indices"]
    if selected_mask != []:
        raise ValueError(f"S2-05 requires the selected S10 arm, got mask {selected_mask}")
    selected = [row for row in factorial["runs"] if row["dataset_id"] == "d1"
                and row["regime"] == "Uniform" and row["masked_obs_indices"] == selected_mask]
    uniform = {row["seed"]: row for row in selected}
    if len(selected) != len(SEEDS) or uniform.keys() != set(SEEDS):
        raise ValueError("Expected five CCR-04 Uniform runs on the selected arm")

    manifest_path = DATASET / "manifest.json"
    data_hash, prereg_hash = file_sha256(manifest_path), file_sha256(PREREG)
    if (data_hash, prereg_hash) != (factorial["manifest_sha256"]["d1"], factorial["prereg_sha256"]):
        raise ValueError("D1 or the preregistration differs from CCR-04")
    configs = THESIS / "configs"
    config = load_d1_config(configs / "dataset_d1.yaml", load_config(configs / "dataset_d0.yaml"))
    verify_dataset(DATASET, read_json(manifest_path), config)
    norm = load_norm(DATASET / "norm.json")

    sim_signature = dict(version=CACHE_VERSION, source=evaluation_source(), numpy=np.__version__)
    lots = {split: scenario_lot(split, sim_signature) for split in (E1_SPLIT, E2_SPLIT)}
    if lots[E1_SPLIT][1] != factorial["scenarios"]:
        raise ValueError("The E1 scenario lot and expert trajectories must match CCR-04")
    heldout_scenarios, _, heldout_lot_hash = lots[E2_SPLIT]
    expert = {
        E1_SPLIT: metrics(evaluate_policy(lots[E1_SPLIT][0], None)),
        E2_SPLIT: cached(
            RUNS / f"{E2_SPLIT}_expert.json", dict(sim_signature, scenario_cache_sha256=heldout_lot_hash),
            lambda: evaluate_heldout_expert(heldout_scenarios, workers),
        ),
    }
    training = dict(
        manifest_sha256=data_hash, prereg_sha256=prereg_hash, masked_obs_indices=selected_mask,
        numpy=np.__version__, torch=str(torch.__version__),
        source=source_signature([THESIS / name for name in (
            "ml/curriculum/batches.py", "ml/models/policy.py", "ml/train_bc.py",
        )]),
    )
    provenance = dict(training=training, simulation=sim_signature)
    runs, heldout_runs = [], []
    for seed in SEEDS:
        plans = build_batch_plans(DATASET, batch_seed=seed, max_third_batches=CAPS)
        common = plans["Uniform"].batches[PHASE1:]
        if (len({plan.batch_multiset_hash for plan in plans.values()}) != 1
                or uniform[seed]["batch_multiset_hash"] != plans["Uniform"].batch_multiset_hash
                or any(
                    (plan.third_batch_counts, plan.phase1_end_update, plan.total_updates, plan.checkpoint_updates)
                    != (CAPS, PHASE1, U, CHECKPOINTS)
                    or not np.array_equal(plan.batches[PHASE1:], common)
                    for plan in plans.values()
                )):
            raise ValueError(f"seed={seed}: CUR-1 triplet disagrees with the preregistration")
        for regime in REGIMES:
            run_started = monotonic()
            plan = plans[regime]
            reused = uniform[seed] if regime == "Uniform" else None
            record, checkpoints = fit_or_resume(seed, regime, plan, selected_mask, reused, training)
            row, heldout = evaluate_run(record, checkpoints, plan, norm, lots, reused, provenance, workers)
            runs.append(row)
            heldout_runs.append(heldout)
            print(f"seed={seed} {regime}: complete in {monotonic() - run_started:.1f}s", flush=True)

    metadata = dict(dataset_id="d1", masked_obs_indices=selected_mask, provenance=provenance)
    write_json(RESULTS / "summary.json", dict(
        metadata, scenarios=lots[E1_SPLIT][1], expert=expert[E1_SPLIT],
        runs=runs, summary_by_regime=summarize(runs),
    ))
    write_json(RESULTS / "heldout_n10_summary.json", dict(
        metadata, split=E2_SPLIT, scenarios=lots[E2_SPLIT][1], expert=expert[E2_SPLIT],
        runs=heldout_runs, summary_by_regime=summarize_heldout(heldout_runs),
    ))
    print(f"E1-full and heldout_n10 complete in {monotonic() - started:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    args = parser.parse_args()
    if args.workers < 2:
        parser.error("--workers requires at least two processes")
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "The E1-full runner is already active.\n")
        run(args.workers)


if __name__ == "__main__":
    main()
